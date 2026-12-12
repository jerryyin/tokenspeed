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

from __future__ import annotations

from typing import Any

import pytest
import tokenspeed_kernel.benchmark.generators.dsv41 as dsv41_generator
import torch
from tokenspeed_kernel.benchmark.harness import BenchmarkCaseError, BenchmarkRequest

_DSV41_CONFIG = {
    "model_profile": "dsv41_flash_tp4",
    "local_heads": 16,
    "swa_window": 128,
    "index_topk": 512,
    "index_heads": 32,
    "candidate_block_size": 8,
    "candidate_topk_blocks": 2048,
}


def _request(mode: str, parameters: dict[str, Any]) -> BenchmarkRequest:
    return BenchmarkRequest(
        family="attention",
        mode=mode,
        parameters={**_DSV41_CONFIG, **parameters},
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )


def test_spread_rows_selects_distinct_sorted_visible_rows() -> None:
    rows, lens = dsv41_generator.spread_rows(torch.tensor([0, 3, 512, 5000]), 512)

    assert lens.tolist() == [0, 3, 512, 512]
    assert (rows[0] == -1).all()
    assert rows[1, :4].tolist() == [0, 1, 2, -1]
    assert rows[2].tolist() == list(range(512))
    long_history = rows[3]
    assert (long_history[1:] > long_history[:-1]).all()
    assert 0 <= long_history.min() and long_history.max() < 5000


def test_pad_query_rows_appends_empty_selections() -> None:
    lens = dsv41_generator.pad_query_rows(torch.tensor([3, 5], dtype=torch.int32), 4, 0)
    slots = dsv41_generator.pad_query_rows(torch.tensor([[7, 8]]), 3, -1)

    assert lens.dtype == torch.int32 and lens.tolist() == [3, 5, 0, 0]
    assert slots.tolist() == [[7, 8], [-1, -1], [-1, -1]]
    with pytest.raises(ValueError, match="cover the live rows"):
        dsv41_generator.pad_query_rows(lens, 2, 0)


def test_served_rows_sets_live_and_launched_rows() -> None:
    assert dsv41_generator.served_rows(90, 6, 90) == (540, 540)
    assert dsv41_generator.served_rows(83, 6, 128) == (498, 768)
    assert dsv41_generator.served_rows(90, 6, 90, 539, 676) == (539, 676)
    assert dsv41_generator.served_rows(43, 6, 43, 256, 256) == (256, 256)
    assert dsv41_generator.served_rows(90, 6, 90, 539) == (539, 540)
    for live, launched, message in [
        (534, None, "live_rows must be an integer"),
        (541, None, "live_rows must be an integer"),
        (True, None, "live_rows must be an integer"),
        (539, 538, "query_rows must be an integer >= the live rows"),
        (539, 676.0, "query_rows must be an integer >= the live rows"),
    ]:
        with pytest.raises(BenchmarkCaseError, match=message):
            dsv41_generator.served_rows(90, 6, 90, live, launched)
    with pytest.raises(BenchmarkCaseError, match="exclusive"):
        dsv41_generator.served_rows(90, 6, 113, 539, 676)


def test_fit_query_rows_empties_rows_past_live() -> None:
    lens = torch.tensor([3, 5, 7, 9], dtype=torch.int32)
    cut = dsv41_generator.fit_query_rows(lens, 2, 3, 0)
    padded = dsv41_generator.fit_query_rows(lens, 3, 6, 0)
    slots = dsv41_generator.fit_query_rows(torch.tensor([[1, 2], [3, 4]]), 1, 3, -1)

    assert cut.dtype == torch.int32 and cut.tolist() == [3, 5, 0]
    assert padded.tolist() == [3, 5, 7, 0, 0, 0]
    assert slots.tolist() == [[1, 2], [-1, -1], [-1, -1]]
    assert lens.tolist() == [3, 5, 7, 9]


def test_prefill_swa_indices_address_retained_prefix_and_chunk() -> None:
    # Prefix 200 retains positions 73..199; the chunk starts at row 127.
    indices = dsv41_generator.prefill_swa_indices(
        torch.tensor([200, 201]), prefix_begin=73, swa_window=128
    )

    assert indices[0].tolist() == list(range(0, 128))
    assert indices[1].tolist() == list(range(1, 129))


def test_prefill_swa_indices_cold_chunk_masks_missing_history() -> None:
    indices = dsv41_generator.prefill_swa_indices(
        torch.tensor([0, 2]), prefix_begin=0, swa_window=4
    )

    assert indices.tolist() == [[-1, -1, -1, 0], [-1, 0, 1, 2]]


def test_prefill_batch_layout_orders_histories_then_swa_keys() -> None:
    # Request 0: prefix 200 (retains 73..199) + 2 tokens; request 1: cold, 3
    # tokens. Ratio 2: histories of 101 and 1 rows, then 129 and 3 SWA rows.
    layout = dsv41_generator.prefill_batch_layout([(200, 2), (0, 3)], 128, 512, 2)

    assert layout["history_rows"] == [101, 1]
    assert layout["swa_rows"] == [129, 3]
    assert layout["workspace_history_rows"] == 102
    assert layout["workspace_rows"] == 102 + 132
    assert layout["positions"].tolist() == [200, 201, 0, 1, 2]
    indices = layout["indices"]
    assert indices.dtype == torch.int32 and indices.shape == (5, 640)
    # windows: request 0 from row 102, request 1 from row 102 + 129
    assert indices[0, :128].tolist() == list(range(102, 230))
    assert indices[1, :128].tolist() == list(range(103, 231))
    assert indices[2, :128].tolist() == [-1] * 127 + [231]
    assert indices[4, 125:128].tolist() == [231, 232, 233]
    # selections: (position + 1) // 2 visible history rows, shifted per request
    assert indices[0, 128:228].tolist() == list(range(100))
    assert indices[0, 228:].tolist() == [-1] * 412
    assert indices[2, 128:].tolist() == [-1] * 512
    assert indices[3, 128:130].tolist() == [101, -1]
    shared = dsv41_generator.prefill_batch_layout(
        [(200, 2), (0, 3)], 128, 512, 2, selection="shared"
    )
    # every query of a request takes its first query's selection
    assert torch.equal(shared["indices"][:, :128], indices[:, :128])
    assert torch.equal(shared["indices"][1, 128:], indices[0, 128:])
    assert shared["indices"][4, 128:].tolist() == [-1] * 512
    with pytest.raises(ValueError, match="selection"):
        dsv41_generator.prefill_batch_layout([(5, 2)], 128, 512, 2, selection="x")
    swa_only = dsv41_generator.prefill_batch_layout([(5, 2)], 128, 512, 0)
    assert swa_only["indices"].shape == (2, 128)
    assert swa_only["workspace_history_rows"] == 0


def test_parse_prefill_requests_reads_pairs_and_refuses_others() -> None:
    assert dsv41_generator.parse_prefill_requests("100000:2048,0:5") == [
        (100000, 2048),
        (0, 5),
    ]
    for bad in ("", "1", "1:0", "-1:4", "a:b", 7):
        with pytest.raises(BenchmarkCaseError):
            dsv41_generator.parse_prefill_requests(bad)


def test_dep8_prefill_suite_loads_served_steps() -> None:
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite

    suite = load_suite(
        Path(__file__).parents[2]
        / "benchmarks"
        / "amd"
        / "gfx950-dsv41-dep8-prefill.json"
    )
    # 42 served steps, 18 of them again with the query and output RoPE
    # (separate and fused), 54 small steps of short histories, and the six
    # E4M3-cache twins of the FP8 history gathers.
    assert len(suite.cases) == 42 + 18 + 54 + 6
    for case in suite.cases:
        pairs = dsv41_generator.parse_prefill_requests(
            case.request.parameters["requests"]
        )
        tokens = sum(t for _, t in pairs)
        step = case.id.split("/")[1].split("-")[0]
        if step == "small":
            _, size, prefix, _, dtype = case.id.split("/")[1].split("-")
            assert pairs == [(int(prefix[1:]), int(size[1:]))]
            assert case.request.parameters["kv_dtype"] == dtype
            continue
        assert tokens == {"s2k": 2048, "s8k": 8192, "s32k": 32768}[step]
        assert all(t <= 8192 for _, t in pairs)
        rope = case.request.parameters.get("qo_rope")
        if rope is not None:
            assert case.request.parameters["kv_dtype"] == "fp8"
            suffix = {"separate": "-ropesep", "fused": "-ropefused"}[rope]
            assert case.id.endswith(suffix)


def test_dsv41_dense_prefill_fp8_needs_requests() -> None:
    request = _request(
        "dsv41_dense_prefill",
        {"prefix_tokens": 0, "tokens": 8, "compress_ratio": 2, "kv_dtype": "fp8"},
    )
    with pytest.raises(BenchmarkCaseError, match="kv_dtype fp8 needs requests"):
        dsv41_generator.prepare_dsv41_dense_prefill(request, None)


@pytest.mark.parametrize(
    ("mode", "prepare", "parameters", "expected_traits"),
    [
        (
            "dsv41_index_topk",
            dsv41_generator.prepare_dsv41_index_topk,
            {
                "batch": 1,
                "q_len_per_req": 6,
                "context_length": 8192,
                "compress_ratio": 2,
                "selection": "full",
                "table_pages": 64,
                "query_chunk_size": 256,
            },
            {
                "index_heads": 32,
                "index_k_format": "mxfp4",
                "index_shards": 1,
                "native_indexer": False,
            },
        ),
        (
            "dsv41_selected_attention",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 83,
                "q_len_per_req": 6,
                "context_length": 196608,
                "compress_ratio": 2,
            },
            {"flashmla_eligible": False},
        ),
        (
            "dsv41_selected_attention_rope",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 83,
                "q_len_per_req": 6,
                "context_length": 196608,
                "compress_ratio": 2,
                "output_rope": True,
                "graph_batch": 128,
            },
            {},
        ),
        (
            "dsv41_dense_prefill",
            dsv41_generator.prepare_dsv41_dense_prefill,
            {"prefix_tokens": 0, "tokens": 64, "compress_ratio": 1},
            {"num_q_heads": 16, "selected_width": 640, "sinks": True},
        ),
        (
            "dsv41_dense_prefill",
            dsv41_generator.prepare_dsv41_dense_prefill,
            {"prefix_tokens": 0, "tokens": 64, "compress_ratio": 0},
            {"selected_width": 128},
        ),
    ],
)
def test_dsv41_generator_selection_traits_match_operation_api(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    prepare: Any,
    parameters: dict[str, object],
    expected_traits: dict[str, object],
) -> None:
    captured: dict[str, object] = {}

    def capture_selection(_request, _platform, selected_mode, _roles, traits):
        captured["mode"] = selected_mode
        captured.update(traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(dsv41_generator, "_select", capture_selection)

    with pytest.raises(RuntimeError, match="selection captured"):
        prepare(_request(mode, parameters), None)

    assert captured["mode"] == mode
    assert expected_traits.items() <= captured.items()


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"compress_ratio": 0}, "compress their history"),
        ({"table_pages": 63}, "table_pages must cover"),
        ({"selection": "unknown"}, "Implemented DSV4.1 selection"),
    ],
)
def test_dsv41_index_topk_rejects_inconsistent_cases(
    parameters: dict[str, object], message: str
) -> None:
    request = _request(
        "dsv41_index_topk",
        {
            "batch": 1,
            "q_len_per_req": 6,
            "context_length": 8192,
            "compress_ratio": 2,
            "selection": "full",
            "table_pages": 64,
            "query_chunk_size": 256,
            **parameters,
        },
    )

    with pytest.raises(BenchmarkCaseError, match=message):
        dsv41_generator.prepare_dsv41_index_topk(request, None)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"graph_batch": 82}, "graph_batch must be an integer >= batch"),
        ({"graph_batch": True}, "graph_batch must be an integer >= batch"),
        ({"output_rope": 1}, "output_rope must be a boolean"),
        ({"selected_kernel": "fast"}, "selected_kernel must be one of"),
        ({"query_rope": "fused"}, "query_rope must be 'separate' or 'fused'"),
        (
            {"output_rope": True, "query_rope": "inline"},
            "query_rope must be 'separate' or 'fused'",
        ),
    ],
)
def test_dsv41_selected_attention_rejects_inconsistent_serving_options(
    parameters: dict[str, object], message: str
) -> None:
    request = _request(
        "dsv41_selected_attention",
        {
            "batch": 83,
            "q_len_per_req": 6,
            "context_length": 196608,
            "compress_ratio": 2,
            **parameters,
        },
    )

    with pytest.raises(BenchmarkCaseError, match=message):
        dsv41_generator.prepare_dsv41_selected_attention(request, None)


def test_dsv41_generator_rejects_unimplemented_model_profile() -> None:
    request = _request(
        "dsv41_dense_prefill",
        {
            "model_profile": "unknown",
            "prefix_tokens": 0,
            "tokens": 64,
            "compress_ratio": 1,
        },
    )

    with pytest.raises(BenchmarkCaseError, match="model_profile"):
        dsv41_generator.prepare_dsv41_dense_prefill(request, None)


def test_dsv41_selected_waves_needs_a_gfx950_registration() -> None:
    with pytest.raises(BenchmarkCaseError, match="needs a gfx950 registration"):
        dsv41_generator._with_selected_waves(
            "gluon_dsv41_selected_attention_rope_gfx1250", lambda: None
        )


def test_dsv41_selected_waves_holds_the_switch_while_invoking() -> None:
    pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    before = selected._waves_default
    seen = []
    invoke = dsv41_generator._with_selected_waves(
        "gluon_dsv41_selected_attention_rope_gfx950",
        lambda: seen.append(selected._waves_default) or "out",
    )
    assert invoke() == "out"
    assert invoke() == "out"
    assert seen == [True, True]
    assert selected._waves_default is before


@pytest.mark.parametrize("contexts", [[200, 700, 130], "200,700,130"])
def test_dsv41_index_topk_context_lengths_give_each_request_its_history(contexts):
    """context_lengths (a list, or a suite's comma string) sets each request's
    context: its last q_len_per_req positions, its own pages after the null
    page, -1 past them; uniform contexts keep the context_length layout."""
    if not torch.cuda.is_available():
        pytest.skip("the generator builds device tensors")
    config = dsv41_generator._resolve_config(
        _request("dsv41_index_topk", {"batch": 3, "context_lengths": contexts})
    )
    lens = dsv41_generator._context_lengths(
        {"context_lengths": contexts}, 3
    )
    assert lens == [200, 700, 130]
    x = dsv41_generator.index_topk_inputs(config, lens, 2, 2, "full", 8, 42)
    assert x["positions"].tolist() == [198, 199, 698, 699, 128, 129]
    assert x["visible"].tolist() == [99, 100, 349, 350, 64, 65]
    # pages: ceil(100 / 64) = 2, ceil(350 / 64) = 6, ceil(65 / 64) = 2 after page 0
    assert x["page_table"][0].tolist() == [1, 2, -1, -1, -1, -1, -1, -1]
    assert x["page_table"][2].tolist() == [3, 4, 5, 6, 7, 8, -1, -1]
    assert x["page_table"][4].tolist() == [9, 10, -1, -1, -1, -1, -1, -1]
    assert x["index_cache"].shape[0] == 11
    with pytest.raises(BenchmarkCaseError, match="context_lengths"):
        dsv41_generator._context_lengths({"context_lengths": [1, 2]}, 3)


def test_dsv41_selected_persistent_needs_a_gfx950_registration() -> None:
    with pytest.raises(BenchmarkCaseError, match="'persistent' needs a gfx950"):
        dsv41_generator._with_selected_waves(
            "gluon_dsv41_selected_attention_rope_gfx1250", lambda: None, True
        )


def test_dsv41_selected_persistent_holds_both_switches_while_invoking() -> None:
    pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    before = (
        selected._waves_default,
        selected._persistent_default,
        selected._persistent_pieces,
    )
    seen = []
    invoke = dsv41_generator._with_selected_waves(
        "gluon_dsv41_selected_attention_rope_gfx950",
        lambda: seen.append(
            (
                selected._waves_default,
                selected._persistent_default,
                selected._persistent_pieces,
            )
        )
        or "out",
        True,
        2,
    )
    assert invoke() == "out"
    waves_only = dsv41_generator._with_selected_waves(
        "gluon_dsv41_selected_attention_rope_gfx950",
        lambda: seen.append((selected._waves_default, selected._persistent_default))
        or "out",
    )
    assert waves_only() == "out"
    assert seen == [(True, True, 2), (True, False)]
    assert (
        selected._waves_default,
        selected._persistent_default,
        selected._persistent_pieces,
    ) == before


def test_dsv41_selected_fp8_needs_a_gfx950_registration() -> None:
    with pytest.raises(BenchmarkCaseError, match="'fp8' needs a gfx950"):
        dsv41_generator._with_selected_waves(
            "gluon_dsv41_selected_attention_rope_gfx1250", lambda: None, fp8=True
        )


def test_dsv41_selected_fp8_holds_the_switches_while_invoking() -> None:
    pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    def state():
        return (
            selected._waves_default,
            selected._persistent_default,
            selected._fp8_default,
        )

    before = state()
    seen = []
    with selected.use_selected_persistent(True):
        invoke = dsv41_generator._with_selected_waves(
            "gluon_dsv41_selected_attention_rope_gfx950",
            lambda: seen.append(state()) or "out",
            fp8=True,
        )
        assert invoke() == "out"
    assert seen == [(True, False, True)]
    assert state() == before


def test_dsv41_selected_fp8_steps_hold_the_switches_while_invoking() -> None:
    pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    def state():
        return (
            selected._waves_default,
            selected._persistent_default,
            selected._fp8_default,
            selected._fp8_early_loads_default,
            selected._fp8_branch_dma_default,
        )

    before = state()
    seen = []
    with selected.use_selected_persistent(True):
        for early, branch in ((True, False), (True, True), (False, True)):
            invoke = dsv41_generator._with_selected_waves(
                "gluon_dsv41_selected_attention_rope_gfx950",
                lambda: seen.append(state()) or "out",
                fp8=True,
                fp8_early_loads=early,
                fp8_branch_dma=branch,
            )
            assert invoke() == "out"
    assert seen == [
        (True, False, True, True, False),
        (True, False, True, True, True),
        (True, False, True, False, True),
    ]
    assert state() == before


@pytest.mark.parametrize(
    "parameters",
    [
        {"selected_kernel": "waves", "fp8_early_loads": True},
        {"selected_kernel": "waves", "fp8_branch_dma": True},
        {"selected_kernel": "fp8", "fp8_early_loads": 1},
        {"selected_kernel": "fp8", "fp8_branch_dma": "yes"},
    ],
)
def test_dsv41_selected_fp8_steps_are_checked(parameters) -> None:
    request = _request(
        "dsv41_selected_attention",
        {
            "local_heads": 64,
            "batch": 2,
            "q_len_per_req": 6,
            "context_length": 4096,
            "compress_ratio": 2,
            **parameters,
        },
    )
    with pytest.raises(BenchmarkCaseError, match="must be a boolean"):
        dsv41_generator.prepare_dsv41_selected_attention(request, None)


@pytest.mark.parametrize(
    "parameters",
    [
        {"selected_kernel": "waves", "persistent_max_pieces": 2},
        {"selected_kernel": "persistent", "persistent_max_pieces": 0},
        {"selected_kernel": "persistent", "persistent_max_pieces": 17},
        {"selected_kernel": "persistent", "persistent_max_pieces": True},
    ],
)
def test_dsv41_selected_persistent_max_pieces_is_checked(parameters) -> None:
    request = _request(
        "dsv41_selected_attention",
        {
            "local_heads": 64,
            "batch": 2,
            "q_len_per_req": 6,
            "context_length": 4096,
            "compress_ratio": 2,
            **parameters,
        },
    )
    with pytest.raises(BenchmarkCaseError, match="persistent_max_pieces"):
        dsv41_generator.prepare_dsv41_selected_attention(request, None)


def test_dsv41_dense_prefill_qo_rope_is_checked() -> None:
    request = _request(
        "dsv41_dense_prefill",
        {"requests": "0:8", "compress_ratio": 2, "kv_dtype": "fp8", "qo_rope": "both"},
    )
    with pytest.raises(BenchmarkCaseError, match="qo_rope must be"):
        dsv41_generator.prepare_dsv41_dense_prefill(request, None)


def test_dep8_decode_suite_pairs_query_rope_cases() -> None:
    """Each served FP8 decode case has a separate- and a fused-query-RoPE twin
    on the same seed; only the fused one names the qo_rope registration."""
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite

    suite = load_suite(
        Path(__file__).parents[2]
        / "benchmarks"
        / "amd"
        / "gfx950-dsv41-dep8-decode.json"
    )
    cases = {case.id: case for case in suite.cases}
    twins = [i for i in cases if "-t6-rope-fp8-q" in i]
    assert len(twins) == 4 * 2 * 3
    for case_id in twins:
        case = cases[case_id]
        base = cases[case_id.replace("-qsep", "").replace("-qfused", "")]
        fused = "-qfused" in case_id
        expected = "fused" if fused else "separate"
        assert case.request.parameters["query_rope"] == expected
        assert case.request.seed == base.request.seed
        assert case.request.registration == (
            "gluon_dsv41_selected_attention_qo_rope_gfx950"
            if fused
            else "gluon_dsv41_selected_attention_rope_gfx950"
        )


def test_dep8_decode_suite_pairs_fp8_steps_query_rope_cases() -> None:
    """Each served FP8 decode case with both opt-in steps (``-fp8eb``) has a
    separate- and a fused-query-RoPE twin on the same seed and parameters, so
    the five decode switches are timed against the four with the separate
    RoPE; only the fused one names the qo_rope registration."""
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite

    suite = load_suite(
        Path(__file__).parents[2]
        / "benchmarks"
        / "amd"
        / "gfx950-dsv41-dep8-decode.json"
    )
    cases = {case.id: case for case in suite.cases}
    twins = [i for i in cases if "-t6-rope-fp8eb-q" in i]
    assert len(twins) == 4 * 2 * 3
    for case_id in twins:
        case = cases[case_id]
        base = cases[case_id.replace("-qsep", "").replace("-qfused", "")]
        fused = "-qfused" in case_id
        params = dict(case.request.parameters)
        assert params.pop("query_rope") == ("fused" if fused else "separate")
        assert params == dict(base.request.parameters)
        assert params["fp8_early_loads"] is True and params["fp8_branch_dma"] is True
        assert case.request.seed == base.request.seed
        assert case.request.registration == (
            "gluon_dsv41_selected_attention_qo_rope_gfx950"
            if fused
            else "gluon_dsv41_selected_attention_rope_gfx950"
        )


def test_dep8_decode_suite_pairs_e4m3_query_rope_cases() -> None:
    """Each served decode case over E4M3 cache rows (``-fp8kv``) has a
    separate- and a fused-query-RoPE twin on the same seed and parameters, so
    the six decode switches (E4M3 rows and the fused RoPE) are timed against
    the five (``-fp8eb-qfused``) and against E4M3 rows with the separate RoPE;
    only the fused one names the qo_rope registration."""
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite

    suite = load_suite(
        Path(__file__).parents[2]
        / "benchmarks"
        / "amd"
        / "gfx950-dsv41-dep8-decode.json"
    )
    cases = {case.id: case for case in suite.cases}
    twins = [i for i in cases if "-t6-rope-fp8kv-q" in i]
    assert len(twins) == 4 * 2 * 3
    for case_id in twins:
        case = cases[case_id]
        base = cases[case_id.replace("-qsep", "").replace("-qfused", "")]
        five = cases[case_id.replace("-fp8kv-", "-fp8eb-")]
        fused = "-qfused" in case_id
        params = dict(case.request.parameters)
        assert params.pop("query_rope") == ("fused" if fused else "separate")
        assert params == dict(base.request.parameters)
        assert params["cache_format"] == "e4m3"
        assert params["fp8_early_loads"] is True
        assert case.request.seed == base.request.seed == five.request.seed
        assert case.request.registration == five.request.registration == (
            "gluon_dsv41_selected_attention_qo_rope_gfx950"
            if fused
            else "gluon_dsv41_selected_attention_rope_gfx950"
        )

@pytest.mark.parametrize(
    "parameters",
    [
        {"selected_kernel": "fp8", "cache_format": "fp4"},
        {"selected_kernel": "waves", "cache_format": "e4m3"},
        {"selected_kernel": "default", "cache_format": "e4m3"},
    ],
)
def test_dsv41_selected_cache_format_is_checked(parameters) -> None:
    """The E4M3 cache rows are read in place by the FP8 mode only."""
    request = _request(
        "dsv41_selected_attention",
        {
            "local_heads": 64,
            "batch": 2,
            "q_len_per_req": 6,
            "context_length": 4096,
            "compress_ratio": 2,
            **parameters,
        },
    )
    with pytest.raises(BenchmarkCaseError, match="cache_format must be"):
        dsv41_generator.prepare_dsv41_selected_attention(request, None)


def test_dsv41_suite_e4m3_twins_match_their_fp8_cases() -> None:
    """Every -fp8kv case of the DEP8 decode suite is its -fp8eb twin with
    E4M3 cache rows (same seed and shape) and the early loads alone."""
    import json
    from pathlib import Path

    suite = (
        Path(__file__).resolve().parents[2]
        / "benchmarks/amd/gfx950/dsv41_flash/dep8_decode.json"
    )
    cases = {c["id"]: c for c in json.loads(suite.read_text())["cases"]}
    twins = [i for i in cases if "-fp8kv" in i]
    assert twins
    for case_id in twins:
        twin = cases[case_id.replace("-fp8kv", "-fp8eb")]["definition"]
        definition = cases[case_id]["definition"]
        parameters = dict(twin["parameters"], cache_format="e4m3")
        parameters["fp8_branch_dma"] = False
        assert definition["parameters"] == parameters
        assert {k: v for k, v in definition.items() if k != "parameters"} == {
            k: v for k, v in twin.items() if k != "parameters"
        }


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"writer": "index", "rows": 8}, "writer"),
        ({"writer": "swa", "rows": 0}, "rows must be a positive integer"),
        ({"writer": "swa", "rows": 8, "cache_format": "fp4"}, "cache_format must be"),
        ({"writer": "global", "rows": 8, "page_stride": 1000}, "page_stride must be"),
        ({"writer": "global", "rows": 8, "pages": 1}, "pages must hold"),
    ],
)
def test_dsv41_cache_insert_parameters_are_checked(parameters, message) -> None:
    request = _request("dsv41_cache_insert", parameters)
    with pytest.raises(BenchmarkCaseError, match=message):
        dsv41_generator.prepare_dsv41_cache_insert(request, None)
