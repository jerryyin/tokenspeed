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
from final_build_kernels import requires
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
    # (separate and fused), 54 small steps of short histories, the six
    # E4M3-cache twins of the FP8 history gathers and six of the BF16 ones
    # (the BF16 prefill workspace over E4M3 rows, the default cache at DEP8).
    assert len(suite.cases) == 42 + 18 + 54 + 6 + 6
    twins = {
        case.id.split("/")[1]: case.request.parameters
        for case in suite.cases
        if case.id.endswith("-kv")
    }
    for step in ("s2k", "s8k", "s32k"):
        for ratio in ("csa2", "csa1"):
            for dtype in ("fp8", "bf16"):
                parameters = twins[f"{step}-{ratio}-{dtype}-kv"]
                assert parameters["cache_format"] == "e4m3"
                assert parameters.get("out_dtype", "bf16") == dtype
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
        (
            {"query_rope": "fused"},
            "query_rope must be 'separate', 'fused' or 'prologue'",
        ),
        (
            {"output_rope": True, "query_rope": "inline"},
            "query_rope must be 'separate', 'fused' or 'prologue'",
        ),
        (
            {"output_rope": True, "query_rope": "separate", "out_group32": True},
            "out_group32 must be a boolean, true only with query_rope 'fused'",
        ),
        (
            {"output_rope": True, "query_rope": "fused", "out_group32": 1},
            "out_group32 must be a boolean, true only with query_rope 'fused'",
        ),
        (
            {"mxfp8_out": True},
            "mxfp8_out must be a boolean, true only with output_rope",
        ),
        (
            {"output_rope": True, "query_rope": "fused", "mxfp8_out": True},
            "mxfp8_out must be a boolean, true only with output_rope",
        ),
        (
            {"output_rope": True, "query_rope": "prologue", "mxfp8_out": 1},
            "mxfp8_out must be a boolean, true only with output_rope",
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
        dsv41_generator._with_selected_kernel(
            "gluon_dsv41_selected_attention_rope_gfx1250", lambda: None, "waves"
        )


def test_dsv41_selected_default_elsewhere_is_the_call_itself() -> None:
    def invoke():
        return "out"

    assert (
        dsv41_generator._with_selected_kernel(
            "gluon_dsv41_selected_attention_rope_gfx1250", invoke, "default"
        )
        is invoke
    )


def _selected_switches(selected):
    return (
        selected._waves_default,
        selected._fp8_default,
        selected._fp8_early_loads_default,
        selected._fp8_branch_dma_default,
    )


@requires(
    "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected", "use_selected_waves"
)
@pytest.mark.parametrize(
    ("kind", "held"),
    [
        # The four-wave kernel and the BF16 eight-wave kernel, whatever the
        # launcher's defaults (the FP8 mode with its steps, by default).
        ("default", (False, False, False, False)),
        ("waves", (True, False, False, False)),
    ],
)
def test_dsv41_selected_kernel_holds_the_switches_while_invoking(kind, held) -> None:
    pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    before = _selected_switches(selected)
    seen = []
    invoke = dsv41_generator._with_selected_kernel(
        "gluon_dsv41_selected_attention_rope_gfx950",
        lambda: seen.append(_selected_switches(selected)) or "out",
        kind,
    )
    assert invoke() == "out"
    assert invoke() == "out"
    assert seen == [held, held]
    assert _selected_switches(selected) == before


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
    lens = dsv41_generator._context_lengths({"context_lengths": contexts}, 3)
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


def test_dsv41_selected_fp8_needs_a_gfx950_registration() -> None:
    with pytest.raises(BenchmarkCaseError, match="'fp8' needs a gfx950"):
        dsv41_generator._with_selected_kernel(
            "gluon_dsv41_selected_attention_rope_gfx1250", lambda: None, "fp8"
        )


@requires(
    "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected", "use_selected_fp8"
)
def test_dsv41_selected_fp8_steps_hold_the_switches_while_invoking() -> None:
    pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    before = _selected_switches(selected)
    seen = []
    for early, branch in ((False, False), (True, False), (True, True), (False, True)):
        invoke = dsv41_generator._with_selected_kernel(
            "gluon_dsv41_selected_attention_rope_gfx950",
            lambda: seen.append(_selected_switches(selected)) or "out",
            "fp8",
            fp8_early_loads=early,
            fp8_branch_dma=branch,
        )
        assert invoke() == "out"
    assert seen == [
        (True, True, False, False),
        (True, True, True, False),
        (True, True, True, True),
        (True, True, False, True),
    ]
    assert _selected_switches(selected) == before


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


def test_dsv41_dense_prefill_qo_rope_is_checked() -> None:
    request = _request(
        "dsv41_dense_prefill",
        {"requests": "0:8", "compress_ratio": 2, "kv_dtype": "fp8", "qo_rope": "both"},
    )
    with pytest.raises(BenchmarkCaseError, match="qo_rope must be"):
        dsv41_generator.prepare_dsv41_dense_prefill(request, None)


@pytest.mark.parametrize("qo_rope", [None, "separate"])
def test_dsv41_dense_prefill_out_group32_needs_the_fused_rope(qo_rope) -> None:
    request = _request(
        "dsv41_dense_prefill",
        {
            "requests": "0:8",
            "compress_ratio": 2,
            "kv_dtype": "fp8",
            "out_group32": True,
            **({"qo_rope": qo_rope} if qo_rope else {}),
        },
    )
    with pytest.raises(BenchmarkCaseError, match="out_group32 must be a boolean"):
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
        assert (
            case.request.registration
            == five.request.registration
            == (
                "gluon_dsv41_selected_attention_qo_rope_gfx950"
                if fused
                else "gluon_dsv41_selected_attention_rope_gfx950"
            )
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


def _topk_datum(ids, lengths, scores):
    from tokenspeed_kernel.benchmark.validation import ValidationDatum

    return ValidationDatum(
        actual=(
            torch.tensor(ids, dtype=torch.int32),
            torch.tensor(lengths, dtype=torch.int32),
        ),
        expected=torch.tensor(scores, dtype=torch.float32),
    )


def test_dsv41_topk_scores_validator_checks_rows_as_the_index_tests_do() -> None:
    """The selected rows' scores match the top scores within the tolerance;
    lengths, -1 padding, order and masked rows are exact."""
    from tokenspeed_kernel.benchmark.validation import (
        OutputValidationSpec,
        validate_output,
    )

    inf = float("inf")
    spec = OutputValidationSpec("dsv41_topk_scores", {"atol": 2e-2, "rtol": 2e-2})
    scores = [[0.5, 0.9, 0.1, 0.89], [0.3, -inf, -inf, -inf]]
    good = _topk_datum([[1, 3], [0, -1]], [2, 1], scores)
    assert validate_output(spec, [good]).passed
    # 0.5 for 0.89: off by more than the tolerance.
    wrong = _topk_datum([[0, 1], [0, -1]], [2, 1], scores)
    assert not validate_output(spec, [wrong]).passed
    # a near tie within the tolerance passes
    tie = [[0.5, 0.9, 0.1, 0.895], [0.3, -inf, -inf, -inf]]
    assert validate_output(spec, [_topk_datum([[1, 3], [0, -1]], [2, 1], tie)]).passed
    for ids, lengths, reason in [
        ([[1, 3], [0, -1]], [2, 2], "length"),
        ([[3, 1], [0, -1]], [2, 1], "ascending"),
        ([[1, 3], [0, 2]], [2, 1], "-1"),
        ([[1, 3], [0, -1]], [2, 0], "length"),
    ]:
        outcome = validate_output(spec, [_topk_datum(ids, lengths, scores)])
        assert not outcome.passed, reason


def test_dsv41_reference_index_scores_maps_pages_and_candidate_blocks() -> None:
    """Every logical row a query may select is scored at the physical row its
    page table maps it to; rows past its visible history, on a missing page
    or outside its candidate blocks score -inf."""
    calls = []

    class FakeDsv41:
        @staticmethod
        def index_score(q, weights, cache, slots, group, out):
            calls.append(slots.clone())
            return torch.where(
                slots >= 0, slots.float(), torch.zeros_like(slots).float()
            )

    table = torch.tensor([[2, -1, 0], [1, 2, -1]], dtype=torch.int32)
    inputs = {
        "page_table": table,
        "visible": torch.tensor([150, 100], dtype=torch.int32),
        "candidate_blocks": None,
        "index_q": torch.zeros((2, 32, 128)),
        "weights": torch.zeros((2, 32)),
        "index_cache": None,
    }
    scores = dsv41_generator.reference_index_scores(FakeDsv41, inputs, 8, 192)
    assert scores.shape == (2, 192)
    assert scores[0, 0] == 128 and scores[0, 63] == 191
    assert torch.isinf(scores[0, 64:128]).all()  # missing page
    assert scores[0, 128] == 0 and scores[0, 149] == 21
    assert torch.isinf(scores[0, 150:]).all()  # past the visible rows
    assert scores[1, 64] == 128 and scores[1, 99] == 163
    assert torch.isinf(scores[1, 100:]).all()
    inputs["candidate_blocks"] = torch.tensor([[1, -1], [0, 12]], dtype=torch.int32)
    blocks = dsv41_generator.reference_index_scores(FakeDsv41, inputs, 8, 192)
    assert torch.isfinite(blocks[0]).nonzero().flatten().tolist() == list(range(8, 16))
    assert torch.isfinite(blocks[1]).nonzero().flatten().tolist() == (
        list(range(8)) + list(range(96, 100))
    )


@pytest.mark.parametrize(
    ("mode", "prepare", "parameters", "match"),
    [
        (
            "dsv41_selected_attention",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 2,
                "q_len_per_req": 6,
                "context_length": 4096,
                "compress_ratio": 1,
                "query_rope": "prologue",
            },
            "with output_rope",
        ),
        (
            "dsv41_selected_attention",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 2,
                "q_len_per_req": 6,
                "context_lengths": "4096,5",
                "compress_ratio": 1,
            },
            "cover the query tokens",
        ),
        (
            "dsv41_selected_attention",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 2,
                "q_len_per_req": 6,
                "context_lengths": "4096",
                "compress_ratio": 1,
            },
            "one positive integer a request",
        ),
        (
            "dsv41_selected_attention",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 2,
                "q_len_per_req": 6,
                "context_length": 4096,
                "compress_ratio": 1,
                "output_rope": True,
                "query_rope": "separate",
                "validation": {"runs": 1},
            },
            "no correctness reference",
        ),
        (
            "dsv41_selected_attention",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 2,
                "q_len_per_req": 6,
                "context_length": 4096,
                "compress_ratio": 1,
                "validation": {"runs": 0},
            },
            "runs must be a positive integer",
        ),
        (
            "dsv41_selected_attention",
            dsv41_generator.prepare_dsv41_selected_attention,
            {
                "batch": 2,
                "q_len_per_req": 6,
                "context_length": 4096,
                "compress_ratio": 1,
                "validation": {"runs": 1, "max_abs": 1},
            },
            "takes atol, rtol, runs",
        ),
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
                "shared_table": True,
                "request_metadata": True,
            },
            "not with shared_table",
        ),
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
                "query_prep": "rope",
                "validation": {"runs": 1},
            },
            "no correctness reference",
        ),
        (
            "dsv41_dense_prefill",
            dsv41_generator.prepare_dsv41_dense_prefill,
            {
                "requests": "0:64",
                "compress_ratio": 1,
                "kv_dtype": "fp8",
                "qo_rope": "separate",
                "validation": {"runs": 1},
            },
            "no correctness reference",
        ),
        (
            "dsv41_dense_prefill",
            dsv41_generator.prepare_dsv41_dense_prefill,
            {
                "requests": "0:64",
                "compress_ratio": 1,
                "kv_dtype": "fp8",
                "validation": {"runs": 1, "atol": 0.01},
            },
            "takes max_relative_error, min_cosine, runs",
        ),
        (
            "dsv41_cache_gather",
            dsv41_generator.prepare_dsv41_cache_gather,
            {"requests": "0:64", "compress_ratio": 1, "validation": {"runs": 1}},
            "no correctness reference",
        ),
        (
            "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
            dsv41_generator.prepare_dsv41_q_norm_swa_scatter,
            {"rows": 492, "live_rows": 500},
            "live_rows must be an integer",
        ),
        (
            "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
            dsv41_generator.prepare_dsv41_q_norm_swa_scatter,
            {"rows": 492, "part": "q_norm", "validation": {"runs": 1}},
            "no correctness reference",
        ),
    ],
)
def test_dsv41_served_options_reject_inconsistent_cases(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    prepare: Any,
    parameters: dict[str, object],
    match: str,
) -> None:
    """The served-shape options (per-request contexts, the query table in the
    rope op, request metadata, the prefill op, the q-norm writer) and the
    validation refuse what they cannot run, before any device work."""

    def no_selection(*args, **kwargs):
        raise RuntimeError("selection reached")

    monkeypatch.setattr(dsv41_generator, "_select", no_selection)
    monkeypatch.setattr(
        dsv41_generator,
        "_request_positions",
        lambda contexts, q_len: (_ for _ in ()).throw(
            BenchmarkCaseError(
                dsv41_generator.BenchmarkStatus.INVALID_CASE,
                "DSV4.1 context_length must cover the query tokens",
            )
            if min(contexts) < q_len
            else RuntimeError("positions reached")
        ),
    )
    with pytest.raises(BenchmarkCaseError, match=match):
        prepare(_request(mode, parameters), None)


def test_dsv41_validation_tolerances_default_to_the_kernel_tests() -> None:
    assert dsv41_generator._validation_config({}, "selected_attention") is None
    assert dsv41_generator._validation_config(
        {"validation": {"runs": 2}}, "selected_attention"
    ) == {"runs": 2, "atol": 0.004, "rtol": 0.008}
    assert dsv41_generator._validation_config({"validation": {}}, "index_topk") == {
        "runs": 1,
        "atol": 2e-2,
        "rtol": 2e-2,
    }
    assert dsv41_generator._validation_config(
        {"validation": {"atol": 0.01}}, "q_norm_swa_scatter"
    ) == {"runs": 1, "atol": 0.01, "rtol": 0.0}


def test_dsv41_rope_registration_takes_the_query_table_on_this_tree() -> None:
    """The query table's prologue ('prologue') is main's contract: its gfx950
    rope registration takes query_cos_sin; a callable without it does not."""
    from tokenspeed_kernel.registry import KernelRegistry, load_builtin_kernels
    from tokenspeed_kernel.selection import SelectedKernel

    def final_build_rope(q, swa, slots, lens, g, gs, gl, sink, scale, s, p, cs):
        return None

    assert not dsv41_generator._takes_query_table(
        SelectedKernel("final", final_build_rope)
    )
    load_builtin_kernels()
    registry = KernelRegistry.get()
    spec = registry.get_by_name("gluon_dsv41_selected_attention_rope_gfx950")
    if spec is None:
        pytest.skip("no gfx950 rope registration on this tree")
    impl = registry.get_impl(spec.name) if hasattr(registry, "get_impl") else None
    if impl is None:
        pytest.skip("the registry does not expose the implementation")
    assert dsv41_generator._takes_query_table(SelectedKernel(spec.name, impl))


def test_dsv41_index_validation_takes_query_rows_only_for_the_indexer() -> None:
    assert dsv41_generator._validation_config(
        {"validation": {"query_rows": 64}}, "index_topk"
    ) == {"runs": 1, "atol": 2e-2, "rtol": 2e-2, "query_rows": 64}
    with pytest.raises(BenchmarkCaseError, match="takes atol, rtol, runs"):
        dsv41_generator._validation_config(
            {"validation": {"query_rows": 64}}, "selected_attention"
        )
    with pytest.raises(BenchmarkCaseError, match="query_rows must be"):
        dsv41_generator._validation_config(
            {"validation": {"query_rows": 0}}, "index_topk"
        )


def test_fp8_attention_validator_holds_rows_to_cosine_and_relative_error():
    """The FP8 kernels' bound (dsv41_fp8_attention): every nonzero reference
    row's cosine and the relative Frobenius error; rows the reference leaves
    zero must stay zero."""
    from tokenspeed_kernel.benchmark.validation import (
        OutputValidationSpec,
        ValidationDatum,
        validate_output,
    )

    spec = OutputValidationSpec(
        "dsv41_fp8_attention", {"min_cosine": 0.99, "max_relative_error": 0.1}
    )
    generator = torch.Generator().manual_seed(5)
    expected = torch.randn((6, 4, 512), generator=generator)
    expected[5] = 0.0
    close = expected + 0.03 * torch.randn((6, 4, 512), generator=generator)
    close[5] = 0.0
    assert validate_output(
        spec, [ValidationDatum(close.bfloat16(), expected.bfloat16())]
    ).passed
    far = expected + 0.3 * torch.randn((6, 4, 512), generator=generator)
    far[5] = 0.0
    assert not validate_output(
        spec, [ValidationDatum(far.bfloat16(), expected.bfloat16())]
    ).passed
    leak = close.clone()
    leak[5, 0, 0] = 1.0
    outcome = validate_output(
        spec, [ValidationDatum(leak.bfloat16(), expected.bfloat16())]
    )
    assert not outcome.passed and "without a key" in outcome.diagnostic


def test_dsv41_selected_attention_mxfp8_out_selects_mains_mxfp8_op(monkeypatch):
    """``mxfp8_out`` selects ``dsv41_selected_attention_rope_mxfp8`` (main's
    CDNA4 decode call whose epilogue writes the grouped MXFP8 wo_a's input),
    validated at its own tolerance."""
    selected = []

    def select(_request, _platform, mode, *_args, **_kwargs):
        selected.append(mode)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(dsv41_generator, "_select", select)
    request = _request(
        "dsv41_selected_attention",
        {
            "batch": 74,
            "q_len_per_req": 6,
            "context_length": 196608,
            "compress_ratio": 2,
            "output_rope": True,
            "query_rope": "prologue",
            "mxfp8_out": True,
            "validation": {"runs": 1},
        },
    )
    with pytest.raises(RuntimeError, match="selection captured"):
        dsv41_generator.prepare_dsv41_selected_attention(request, None)
    assert selected == ["dsv41_selected_attention_rope_mxfp8"]
    tolerance = dsv41_generator.VALIDATION_TOLERANCES["selected_attention_mxfp8"]
    assert tolerance == {"atol": 0.004, "rtol": 0.075}
