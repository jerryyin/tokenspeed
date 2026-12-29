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

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import tokenspeed_kernel.benchmark.ci as benchmark_ci
import torch
from final_build_kernels import requires
from tokenspeed_kernel.benchmark.ci import (
    SuiteConfigError,
    load_suite,
    main,
    run_suite,
)
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkStatus,
    KernelBenchmarkResult,
)

_REVISION = "a" * 40
# The AMD suites (benchmarks/amd) of this tree.
_AMD_SUITES = Path(__file__).parents[2] / "benchmarks" / "amd"
_ENVIRONMENT = {
    "vendor": "amd",
    "arch": "9.5",
    "device_name": "test accelerator",
    "device_count": 1,
}


def _definition(*, seed: int = 42) -> dict:
    return {
        "family": "gemm",
        "mode": "bmm",
        "parameters": {
            "batch": 12,
            "M": 1,
            "N": 512,
            "K": 128,
            "dtype": "bfloat16",
        },
        "registration": "gluon_bmm_a16w16_gfx950",
        "seed": seed,
    }


def _policy() -> dict:
    return {
        "max_regression_relative": 0.1,
        "max_regression_absolute_us": 0.5,
    }


def _suite_payload(cases: list[dict] | None = None) -> dict:
    if cases is None:
        cases = [
            {
                "id": "gemm.bmm/example",
                "comparison_epoch": 1,
                "definition": _definition(),
                "policy": _policy(),
            }
        ]
    return {
        "schema_version": 1,
        "suite_id": "unit-amd-gfx950",
        "environment": {"vendor": "amd", "arch": "9.5"},
        "timer": {
            "eager_warmup_iterations": 5,
            "replay_warmup_iterations": 3,
            "measurement_blocks": 5,
        },
        "min_regression_absolute_us": 0.5,
        "cases": cases,
    }


def _write_suite(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _success_result(request) -> KernelBenchmarkResult:
    return KernelBenchmarkResult(
        status=BenchmarkStatus.SUCCESS,
        family=request.family,
        mode=request.mode,
        parameters=request.parameters,
        selection_mode=request.selection_mode,
        requested_solution=request.solution,
        requested_registration=request.registration,
        cold_cache=request.cold_cache,
        seed=request.seed,
        platform_vendor="amd",
        platform_arch="9.5",
        device_name="test accelerator",
        registration_name="gluon_bmm_a16w16_gfx950",
        solution="gluon",
        samples_us=(1.0, 1.1, 1.2, 1.1, 1.0),
        median_us=1.1,
        p90_us=1.18,
        min_us=1.0,
        max_us=1.2,
        relative_mad=0.09,
        eager_warmup_iterations=5,
        replay_warmup_iterations=3,
        measurement_blocks=5,
        correctness={"passed": True, "runs": 5},
    )


def test_gfx950_suite_selects_exact_registrations():
    suite_path = Path(__file__).parents[2] / "benchmarks" / "amd" / "gfx950.json"
    suite = load_suite(suite_path)

    assert suite.suite_id == "amd-gfx950-registration-kernels"
    assert suite.required_environment == {"vendor": "amd", "arch": "9.5"}
    assert suite.timer.eager_warmup_iterations == 5
    assert suite.timer.replay_warmup_iterations == 3
    assert suite.default_measurement_blocks == 30


def test_gfx950_dsv41_prefill_indexer_suite_sweeps_one_request_chunk():
    """The served prefill indexer window: one request's chunk (a shared page-table row) at a start position,
    whose table covers exactly its compressed history, at both index layer kinds."""
    suite_path = (
        Path(__file__).parents[2]
        / "benchmarks"
        / "amd"
        / "gfx950-dsv41-dep8-prefill-indexer.json"
    )
    suite = load_suite(suite_path)

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-prefill-indexer"
    assert len(suite.cases) == 18
    for case in suite.cases:
        parameters = case.request.parameters
        chunk = parameters["q_len_per_req"]
        context = int(parameters["context_lengths"])
        ratio = parameters["compress_ratio"]
        assert parameters["batch"] == 1 and parameters["shared_table"] is True
        assert parameters["query_chunk_size"] == min(8192, chunk)
        assert parameters["table_pages"] == -(-(context // ratio) // 64)
        assert parameters["selection"] == ("full" if ratio == 2 else "full_candidates")
        assert case.id.endswith(f"-c{chunk}-s{context - chunk}")


def test_gfx950_dsv41_dense_tiles_suite_sweeps_the_decode_rows():
    """The DEP8 dense, shared-expert, DSpark and Engram GEMMs at rows
    257-1,024 on a 16-row grid (with 513 and 769), the served selection beside
    each forced UE8M0 large-tile candidate (large_tile_config), cold cache and
    validated."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-dense-tiles.json")

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-dense-tiles"
    rows = sorted({257, 513, 769} | set(range(272, 1025, 16)))
    shapes = {
        "wq_a_wkv": (1792, 5120, 10),
        "wq_b": (32768, 1280, 2),
        "wo_b": (5120, 8192, 8),
        "idx_wq_b": (4096, 1280, 5),
        "shared_gate_up": (4608, 5120, 7),
        "shared_down": (5120, 2304, 6),
        "dspark_context_wkv": (1536, 5120, 10),
        "engram_wkv": (25600, 6144, 2),
        "dspark_main_proj": (5120, 15360, 8),
    }
    assert len(suite.cases) == len(rows) * sum(1 + c for _, _, c in shapes.values())
    for name, (n, k, candidates) in shapes.items():
        requests = [
            case.request
            for case in suite.cases
            if case.id.startswith(f"dsv41_flash.dep8_dense_tiles.gemm.mm/{name}-")
        ]
        assert len(requests) == len(rows) * (1 + candidates)
        served = [r for r in requests if "large_tile_config" not in r.parameters]
        assert sorted(r.parameters["M"] for r in served) == rows
        tiles = {
            tuple(r.parameters["large_tile_config"])
            for r in requests
            if "large_tile_config" in r.parameters
        }
        assert len(tiles) == candidates
        for request in requests:
            assert (request.parameters["N"], request.parameters["K"]) == (n, k)
            assert request.parameters["block_size"] == [1, 32]
            assert request.parameters["validation"] == {"runs": 1}
            assert request.cold_cache is True


def test_gfx950_dsv41_mix_tiles_suite_sweeps_the_mix_rows():
    """The DEP8 dense, shared-expert, DSpark and Engram GEMMs at a Mix
    pass's rows (8,192, 16,384, 22,408 and 32,768 a GPU), timed eager as the
    Mix pass runs, the served selection beside each forced UE8M0 large tile
    other than 256x256 (large_tile_config), cold cache and validated."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-mix-tiles.json")

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-mix-tiles"
    rows = [8192, 16384, 22408, 32768]
    tiles = {(128, 256, 1), (256, 128, 1), (128, 128, 1), (128, 64, 1)}
    tiles |= {(64, 128, 1), (64, 64, 1)}
    shapes = {
        "wq_a_wkv": (1792, 5120),
        "wq_b": (32768, 1280),
        "wo_b": (5120, 8192),
        "idx_wq_b": (4096, 1280),
        "shared_gate_up": (4608, 5120),
        "shared_down": (5120, 2304),
        "dspark_context_wkv": (1536, 5120),
        "engram_wkv": (25600, 6144),
        "dspark_main_proj": (5120, 15360),
    }
    assert len(suite.cases) == len(rows) * len(shapes) * (1 + len(tiles))
    for name, (n, k) in shapes.items():
        requests = [
            case.request
            for case in suite.cases
            if case.id.startswith(f"dsv41_flash.dep8_mix_tiles.gemm.mm/{name}-")
        ]
        served = [r for r in requests if "large_tile_config" not in r.parameters]
        assert sorted(r.parameters["M"] for r in served) == rows
        forced = [
            tuple(r.parameters["large_tile_config"])
            for r in requests
            if "large_tile_config" in r.parameters
        ]
        assert sorted(forced) == sorted(list(tiles) * len(rows))
        for request in requests:
            assert (request.parameters["N"], request.parameters["K"]) == (n, k)
            assert request.parameters["block_size"] == [1, 32]
            assert request.parameters["validation"] == {"runs": 1}
            assert request.cold_cache is True
            assert request.timing_mode == "eager"


def test_gfx950_dsv41_decode_tiles_suite_sweeps_the_decode_kernel_rows():
    """The DEP8 dense GEMMs' served selection at the decode kernel's rows
    (1-256 by bucket, then 257-1,024 on the dense-tile grid) and, at 257-1,024,
    forced decode-kernel candidates (decode_config) for the shapes the decode
    kernel may serve there (one-wave-row 128x64 and 64x128 tiles among them,
    B straight to registers with a preshuffled weight); the decode kernel's TP4 shapes' served selection
    at 1-512 rows; cold cache and validated."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-decode-tiles.json")

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-decode-tiles"
    high = sorted({257, 513, 769} | set(range(272, 1025, 16)))
    low = [1, 6, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]
    shapes = {
        "wq_a_wkv": (1792, 5120, 15),
        "wq_b": (32768, 1280, 12),
        "wo_b": (5120, 8192, 15),
        "idx_wq_b": (4096, 1280, 15),
        "shared_gate_up": (4608, 5120, 15),
        "shared_down": (5120, 2304, 15),
        "dspark_context_wkv": (1536, 5120, 15),
        "engram_wkv": (25600, 6144, 0),
        "dspark_main_proj": (5120, 15360, 0),
    }
    tp4 = [(8192, 1280), (5120, 2048), (1152, 5120), (5120, 576)]
    tp4_rows = low + [288, 320, 384, 448, 512]
    assert len(suite.cases) == sum(
        len(low) + len(high) * (1 + c) for _, _, c in shapes.values()
    ) + len(tp4) * len(tp4_rows)
    served_tp4 = [
        case.request
        for case in suite.cases
        if case.id.startswith("dsv41_flash.dep8_decode_tiles.gemm.mm/tp4-")
    ]
    for n, k in tp4:
        rows = [
            r.parameters["M"]
            for r in served_tp4
            if (r.parameters["N"], r.parameters["K"]) == (n, k)
        ]
        assert sorted(rows) == tp4_rows
    assert all("decode_config" not in r.parameters for r in served_tp4)
    for name, (n, k, candidates) in shapes.items():
        requests = [
            case.request
            for case in suite.cases
            if case.id.startswith(f"dsv41_flash.dep8_decode_tiles.gemm.mm/{name}-")
        ]
        served = [r for r in requests if "decode_config" not in r.parameters]
        assert sorted(r.parameters["M"] for r in served) == low + high
        forced = [r for r in requests if "decode_config" in r.parameters]
        assert len(forced) == len(high) * candidates
        assert {r.parameters["M"] for r in forced} <= set(high)
        assert len({tuple(r.parameters["decode_config"]) for r in forced}) == candidates
        for request in requests:
            assert (request.parameters["N"], request.parameters["K"]) == (n, k)
            assert request.parameters["block_size"] == [1, 32]
            assert request.parameters["validation"] == {"runs": 1}
            assert request.cold_cache is True


def test_gfx950_dsv41_decode_ext_tiles_suite_sweeps_the_extension_rows():
    """r3-gemm's screen sweep at r2-h6-H's rows, one case a row (so a case ID
    names its rows): the DEP8 decode-kernel extension
    (TOKENSPEED_DSV41_MXFP8_DECODE_EXT), wq_a_wkv and idx_wq_b at 522-636 rows
    and wo_b at 426-510, each the served selection and forced decode configs,
    the extension's own entry among them; and wo_b, wq_b and wq_a_wkv at
    32,768 rows, the served selection and three forced large tiles, eager.
    Served weight preparation, cold cache, validated."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-decode-ext-tiles.json")

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-decode-ext-tiles"
    decode_rows = {
        "wq_a_wkv": ((1792, 5120), [522, 558, 594, 636], 4),
        "idx_wq_b": ((4096, 1280), [522, 558, 594, 636], 4),
        "wo_b": ((5120, 8192), [426, 468, 486, 510], 5),
    }
    entries = {
        "wq_a_wkv": (64, 64, 256, 1, 4, 4, 1, 8),
        "idx_wq_b": (64, 128, 256, 1, 4, 3, 1, 8),
        "wo_b": (128, 128, 128, 2, 4, 4, 1, 8),
    }
    prompt = {"wo_b": (5120, 8192), "wq_b": (32768, 1280), "wq_a_wkv": (1792, 5120)}
    tiles = [(128, 256, 1), (256, 128, 1), (128, 128, 1)]
    prefix = "dsv41_flash.dep8_decode_ext_tiles.gemm.mm/"
    assert len(suite.cases) == sum(
        len(rows) * (1 + c) for _, rows, c in decode_rows.values()
    ) + len(prompt) * (1 + len(tiles))
    assert len({case.id for case in suite.cases}) == len(suite.cases)
    for case in suite.cases:
        p = case.request.parameters
        assert isinstance(p["M"], int) and f"-m{p['M']}-" in case.id
        assert p["block_size"] == [1, 32] and p["weight_preparation"] == "served"
        assert p["validation"] == {"runs": 1} and case.request.cold_cache is True
        assert (case.request.timing_mode == "eager") is (p["M"] == 32768)
    for name, ((n, k), rows, candidates) in decode_rows.items():
        for m in rows:
            requests = [
                c.request
                for c in suite.cases
                if c.id.startswith(f"{prefix}{name}-m{m}-n{n}-k{k}-")
            ]
            assert sum("decode_config" not in r.parameters for r in requests) == 1
            forced = {
                tuple(r.parameters["decode_config"])
                for r in requests
                if "decode_config" in r.parameters
            }
            assert len(forced) == candidates and entries[name] in forced
    for name, (n, k) in prompt.items():
        requests = [
            c.request
            for c in suite.cases
            if c.id.startswith(f"{prefix}{name}-m32768-n{n}-k{k}-")
        ]
        forced = sorted(
            tuple(r.parameters["large_tile_config"])
            for r in requests
            if "large_tile_config" in r.parameters
        )
        assert len(requests) == 1 + len(tiles) and forced == sorted(tiles)


def test_gfx950_dsv41_mhc_seam_suite_covers_the_served_rows():
    """The DEP8 decode rows (6 x 64, 75, 84, 100), the Mix pass's 22,408
    prompt tokens, and a 2,000-launch layer sequence in graph replay and eager;
    the decode rows with 592 and 768 (and 6-336 and 1,024, the switch's other
    decode rows), four-kernel and with post and apply-pre fused
    (``fused_input``), and the fused layer sequence in graph replay; and
    both seams at a Mix pass's rows a GPU (8,192-32,768, with 450-768 and
    the 2,048-4,096 edge), four-kernel and fused, timed eager as the Mix pass
    runs; and the fused seams at 8,192-16,384 rows, where the fused kernel's
    non-temporal accesses start to pay (TOKENSPEED_MHC_POST_APPLY_PRE_STREAM_TOKENS)."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-mhc-seam.json")

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-mhc-seam"
    by_id = {case.id: case.request for case in suite.cases}
    assert len(by_id) == 110
    for consumer in ("attention", "ffn"):
        rows = sorted(
            request.parameters["tokens"]
            for case_id, request in by_id.items()
            if case_id.startswith(f"dsv41_flash.dep8.mhc_seam/{consumer}_")
        )
        assert rows == [384, 450, 504, 600, 22408]
        for variant, fused in (("decode", False), ("fused-input", True)):
            requests = [
                request
                for case_id, request in by_id.items()
                if case_id.startswith(
                    f"dsv41_flash.dep8.mhc_seam/{consumer}-{variant}_"
                )
            ]
            assert sorted(r.parameters["tokens"] for r in requests) == [
                6,
                64,
                128,
                256,
                336,
                384,
                450,
                504,
                592,
                600,
                768,
                1024,
            ]
            assert all(
                r.parameters.get("fused_input", False) is fused for r in requests
            )
            assert all(r.cold_cache for r in requests)
        for variant, fused in (("mix", False), ("fused-input-mix", True)):
            requests = [
                request
                for case_id, request in by_id.items()
                if case_id.startswith(
                    f"dsv41_flash.dep8.mhc_seam/{consumer}-{variant}_"
                )
            ]
            assert sorted(r.parameters["tokens"] for r in requests) == [
                450,
                592,
                768,
                2048,
                4096,
                8192,
                16384,
                22408,
                32768,
            ]
            assert all(
                r.parameters.get("fused_input", False) is fused for r in requests
            )
            assert all(r.cold_cache for r in requests)
            assert {r.timing_mode for r in requests} == {"eager"}
        edge = [
            request
            for case_id, request in by_id.items()
            if case_id.startswith(
                f"dsv41_flash.dep8.mhc_seam/{consumer}-fused-input-edge_"
            )
        ]
        assert sorted(r.parameters["tokens"] for r in edge) == [
            8192,
            10240,
            12288,
            14336,
            16384,
        ]
        assert all(r.parameters["fused_input"] is True for r in edge)
        assert all(r.cold_cache for r in edge)
        assert {r.timing_mode for r in edge} == {"eager"}
    fused_layers = [
        request
        for case_id, request in by_id.items()
        if case_id.startswith("dsv41_flash.dep8.mhc_seam/layer-graph-fused-input_")
    ]
    assert sorted(r.parameters["tokens"] for r in fused_layers) == [450, 504]
    assert all(r.parameters["fused_input"] is True for r in fused_layers)
    for mode in ("graph", "eager"):
        requests = [
            request
            for case_id, request in by_id.items()
            if case_id.startswith(f"dsv41_flash.dep8.mhc_seam/layer-{mode}_")
        ]
        assert sorted(r.parameters["tokens"] for r in requests) == [450, 504]
        assert all(r.parameters["repeats"] == 200 for r in requests)
        assert all(r.cold_cache is False for r in requests)
        assert {r.timing_mode for r in requests} == {
            "eager" if mode == "eager" else "graph_replay"
        }


def test_gfx950_dsv41_hipblaslt_suite_covers_the_blas_gemms_at_served_rows():
    """DEP8's hipBLASLt GEMMs at decode rows 6 x {64, 75, 84, 100} (the draft
    head 5 x) and the Mix pass's mean and largest prompt rows, cold."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-hipblaslt.json")
    assert suite.suite_id == "amd-gfx950-dsv41-dep8-hipblaslt"
    decode, mix, draft = [384, 450, 504, 600], [22408, 31083], [320, 375, 420, 500]
    rows: dict[tuple, list[int]] = {}
    for case in suite.cases:
        p = case.request.parameters
        assert case.request.cold_cache
        key = (case.request.mode, p["N"], p["K"], p.get("out_dtype", p["dtype"]))
        rows.setdefault(key, []).append(p["M"])
        assert case.id.split("-m")[1].startswith(f"{p['M']}-")
        if case.request.mode == "grouped_bf16_projection":
            assert (p["groups"], p["x_token_stride"]) == (8, 8 * 4096)
        else:
            assert case.request.registration == "torch_mm"
    assert {key: sorted(m) for key, m in rows.items()} == {
        ("grouped_bf16_projection", 1024, 4096, "bfloat16"): decode + mix,
        ("mm", 384, 5120, "float32"): decode + mix,
        ("mm", 129280, 5120, "bfloat16"): decode,
        ("mm", 129280, 5120, "float32"): draft,
        ("mm", 1056, 5120, "float32"): decode + mix,
        ("mm", 544, 5120, "bfloat16"): decode + mix,
        ("mm", 128, 512, "bfloat16"): decode + mix,
    }


def test_gfx950_dsv41_indexer_route_suites_cover_the_served_shapes():
    """The route grids: decode 1-160 requests x 6 rows at 1k-1M-token contexts (at most 2**24 tokens a
    rank) at the served table capacities, each point on the one-level and the two-level registration
    with one seed; prefill one request's chunk of 1-8,192 rows at starts 0 to 1M, its table as wide as
    its compressed history, only where the runtime calls index_topk (more than index_topk keys;
    consumers where it selects from candidates)."""
    root = Path(__file__).parents[2] / "benchmarks" / "amd"
    decode = load_suite(root / "gfx950-dsv41-dep8-indexer-route.json")
    assert decode.suite_id == "amd-gfx950-dsv41-dep8-indexer-route"
    points = {}
    for case in decode.cases:
        p = case.request.parameters
        batch, context = p["batch"], p["context_length"]
        assert 1 <= batch <= 160 and 1024 <= context <= 1 << 20
        assert batch * context <= 1 << 24 and p["q_len_per_req"] == 6
        assert p["query_chunk_size"] == min(8192, 6 * batch)
        assert p["table_pages"] == (8192 if p["compress_ratio"] == 2 else 16384)
        walk32 = case.id.endswith("-walk32")
        assert case.request.registration == (
            "gluon_dsv41_index_topk_walk32_gfx950"
            if walk32
            else "gluon_dsv41_index_topk_gfx950"
        )
        key = case.id.removesuffix("-walk32")
        assert key.endswith(f"-b{batch}-t6-c{context}")
        points.setdefault(key, set()).add((walk32, case.request.seed))
    assert len(points) == 1020
    assert all(len(v) == 2 and len({s for _, s in v}) == 1 for v in points.values())

    prefill = load_suite(root / "gfx950-dsv41-dep8-prefill-indexer-route.json")
    assert prefill.suite_id == "amd-gfx950-dsv41-dep8-prefill-indexer-route"
    assert len(prefill.cases) == 511
    for case in prefill.cases:
        p = case.request.parameters
        rows, context, ratio = (
            p["q_len_per_req"],
            int(p["context_lengths"]),
            p["compress_ratio"],
        )
        assert p["batch"] == 1 and p["shared_table"] is True and 1 <= rows <= 8192
        assert p["query_chunk_size"] == min(8192, rows)
        assert p["table_pages"] == -(-(context // ratio) // 64)
        assert context // ratio > 512
        if p["selection"] == "reindex":
            assert context // ratio > 2048 * 8
        assert case.id.endswith(f"-r{rows}-s{context - rows}")


def test_load_suite_includes_case_files(tmp_path):
    fragment_path = tmp_path / "operation.json"
    fragment_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "common_parameters": {
                    "model_profile": "test-model",
                    "M": 4,
                },
                "cases": [
                    {
                        "id": "gemm.bmm/included",
                        "comparison_epoch": 1,
                        "definition": _definition(seed=43),
                        "policy": _policy(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    payload = _suite_payload()
    payload["case_files"] = [fragment_path.name]

    suite = load_suite(_write_suite(tmp_path, payload))

    assert [case.id for case in suite.cases] == [
        "gemm.bmm/example",
        "gemm.bmm/included",
    ]
    included = next(case for case in suite.cases if case.id.endswith("included"))
    assert included.request.parameters["model_profile"] == "test-model"
    assert included.request.parameters["M"] == 1


def test_load_suite_applies_case_measurement_block_overrides(tmp_path):
    cases = [
        {
            "id": "gemm.bmm/default",
            "comparison_epoch": 1,
            "definition": _definition(seed=42),
            "policy": _policy(),
        },
        {
            "id": "gemm.bmm/override",
            "comparison_epoch": 1,
            "definition": _definition(seed=43),
            "measurement_blocks": 30,
            "policy": _policy(),
        },
    ]

    suite = load_suite(_write_suite(tmp_path, _suite_payload(cases)))

    assert {case.id: case.measurement_blocks for case in suite.cases} == {
        "gemm.bmm/default": 5,
        "gemm.bmm/override": 30,
    }


def test_load_suite_expands_parameter_lists_as_cartesian_product(tmp_path):
    definition = _definition()
    definition["parameters"]["N"] = [32, 64]
    definition["parameters"]["M"] = [1, 2]
    definition["parameters"]["metadata"] = {"values": [7, 8]}
    definition["parameters"]["literal_shape"] = [[7, 8]]
    payload = _suite_payload(
        [
            {
                "id": "gemm.bmm/listed",
                "comparison_epoch": 1,
                "definition": definition,
                "policy": _policy(),
            }
        ]
    )

    suite = load_suite(_write_suite(tmp_path, payload))

    assert {
        case.id: (case.request.parameters["M"], case.request.parameters["N"])
        for case in suite.cases
    } == {
        "gemm.bmm/listed_0": (1, 32),
        "gemm.bmm/listed_1": (1, 64),
        "gemm.bmm/listed_2": (2, 32),
        "gemm.bmm/listed_3": (2, 64),
    }
    assert all(
        case.request.parameters["metadata"] == {"values": [7, 8]}
        for case in suite.cases
    )
    assert all(
        case.request.parameters["literal_shape"] == [7, 8] for case in suite.cases
    )


def test_case_filters_match_expanded_ids_with_or_semantics(tmp_path):
    definition = _definition()
    definition["parameters"]["N"] = [32, 64]
    definition["parameters"]["M"] = [1, 2]
    payload = _suite_payload(
        [
            {
                "id": "gemm.bmm/listed",
                "comparison_epoch": 1,
                "definition": definition,
                "policy": _policy(),
            }
        ]
    )

    suite = load_suite(
        _write_suite(tmp_path, payload),
        [r"_0$", r"_3$"],
    )

    assert [case.id for case in suite.cases] == [
        "gemm.bmm/listed_0",
        "gemm.bmm/listed_3",
    ]


def test_load_suite_preserves_id_for_one_literal_list_value(tmp_path):
    definition = _definition()
    definition["parameters"]["literal_shape"] = [[7, 8]]

    suite = load_suite(_write_suite(tmp_path, _suite_payload()))
    payload = _suite_payload()
    payload["cases"][0]["definition"] = definition
    suite = load_suite(_write_suite(tmp_path, payload))

    assert suite.cases[0].id == "gemm.bmm/example"
    assert suite.cases[0].request.parameters["literal_shape"] == [7, 8]


def test_load_suite_rejects_empty_parameter_list(tmp_path):
    definition = _definition()
    definition["parameters"]["M"] = []
    payload = _suite_payload(
        [
            {
                "id": "gemm.bmm/empty",
                "comparison_epoch": 1,
                "definition": definition,
                "policy": _policy(),
            }
        ]
    )

    with pytest.raises(SuiteConfigError, match="M must not be an empty list"):
        load_suite(_write_suite(tmp_path, payload))


def test_run_suite_uses_one_timer_and_emits_deterministic_envelope(tmp_path):
    cases = [
        {
            "id": "gemm.bmm/z-case",
            "comparison_epoch": 2,
            "definition": _definition(seed=43),
            "policy": _policy(),
        },
        {
            "id": "gemm.bmm/a-case",
            "comparison_epoch": 1,
            "definition": _definition(seed=42),
            "policy": _policy(),
        },
    ]
    suite = load_suite(_write_suite(tmp_path, _suite_payload(cases)))
    created_configs = []
    requests = []
    measurement_counts = []

    class Harness:
        def run(self, request, *, measurement_blocks):
            requests.append(request)
            measurement_counts.append(measurement_blocks)
            return _success_result(request)

    def harness_factory(config):
        created_configs.append(config)
        return Harness()

    payload = run_suite(
        suite,
        _REVISION,
        harness_factory=harness_factory,
        environment_provider=lambda: _ENVIRONMENT,
    )

    assert payload.keys() == {
        "schema_version",
        "suite_id",
        "revision",
        "environment",
        "timer",
        "cases",
    }
    assert payload["schema_version"] == 1
    assert payload["revision"] == _REVISION
    assert payload["environment"] == _ENVIRONMENT
    assert payload["timer"] == {
        "eager_warmup_iterations": 5,
        "replay_warmup_iterations": 3,
        "measurement_blocks": 5,
    }
    assert len(created_configs) == 1
    assert [case["id"] for case in payload["cases"]] == [
        "gemm.bmm/a-case",
        "gemm.bmm/z-case",
    ]
    assert [case["comparison_epoch"] for case in payload["cases"]] == [1, 2]
    assert [request.seed for request in requests] == [42, 43]
    assert measurement_counts == [5, 5]
    assert payload["cases"][0]["result"]["status"] == "success"
    assert payload["cases"][0]["result"] == {
        "status": "success",
        "registration_name": "gluon_bmm_a16w16_gfx950",
        "cold_cache": True,
        "timing_mode": "graph_replay",
        "metric": "device_time_per_invocation",
        "unit": "us",
        "samples_us": [1.0, 1.1, 1.2, 1.1, 1.0],
        "correctness": {"passed": True, "runs": 5},
        "error_phase": None,
        "error_type": None,
        "error_message": None,
    }
    assert payload["cases"][0]["policy"] == _policy()
    assert payload["cases"][0].keys() == {
        "id",
        "comparison_epoch",
        "definition",
        "policy",
        "measurement_blocks",
        "result",
    }
    assert payload["cases"][0]["measurement_blocks"] == 5


def test_run_suite_uses_one_harness_for_mixed_measurement_blocks(tmp_path):
    cases = [
        {
            "id": "gemm.bmm/default",
            "comparison_epoch": 1,
            "definition": _definition(seed=42),
            "policy": _policy(),
        },
        {
            "id": "gemm.bmm/override",
            "comparison_epoch": 1,
            "definition": _definition(seed=43),
            "measurement_blocks": 30,
            "policy": _policy(),
        },
    ]
    suite = load_suite(_write_suite(tmp_path, _suite_payload(cases)))
    runs = []

    class Harness:
        def run(self, request, *, measurement_blocks):
            runs.append((request.seed, measurement_blocks))
            return _success_result(request)

    payload = run_suite(
        suite,
        _REVISION,
        harness_factory=lambda _config: Harness(),
        environment_provider=lambda: _ENVIRONMENT,
    )

    assert runs == [(42, 5), (43, 30)]
    assert [case["measurement_blocks"] for case in payload["cases"]] == [5, 30]


def test_run_suite_validate_off_skips_each_cases_validation(tmp_path):
    """validate=False reaches every harness run and marks the envelope; the
    default passes no validate option and keeps the envelope's keys."""
    suite = load_suite(_write_suite(tmp_path, _suite_payload()))
    calls = []

    class Harness:
        def run(self, request, **options):
            calls.append(options)
            return _success_result(request)

    default = run_suite(
        suite,
        _REVISION,
        harness_factory=lambda _config: Harness(),
        environment_provider=lambda: _ENVIRONMENT,
    )
    off = run_suite(
        suite,
        _REVISION,
        harness_factory=lambda _config: Harness(),
        environment_provider=lambda: _ENVIRONMENT,
        validate=False,
    )

    assert calls == [
        {"measurement_blocks": 5},
        {"measurement_blocks": 5, "validate": False},
    ]
    assert "validation" not in default
    assert off["validation"] == "off"
    assert {k: v for k, v in off.items() if k != "validation"} == default


@pytest.mark.parametrize(
    ("argv", "expected"), [([], {}), (["--validate", "off"], {"validate": False})]
)
def test_main_validate_option_reaches_run_suite(tmp_path, monkeypatch, argv, expected):
    suite_path = _write_suite(tmp_path, _suite_payload())
    seen = []

    def fake_run_suite(_suite, _revision, **options):
        seen.append(
            {
                k: v
                for k, v in options.items()
                if k not in ("harness_factory", "environment_provider", "profiler")
            }
        )
        return {"schema_version": 1, "cases": []}

    monkeypatch.setattr(benchmark_ci, "run_suite", fake_run_suite)
    monkeypatch.setenv("TOKENSPEED_KERNEL_BENCHMARK_PROFILER", "none")
    output = tmp_path / "result.json"
    exit_code = main(
        ["--suite", str(suite_path), "--revision", _REVISION, "--output", str(output)]
        + argv
    )

    assert exit_code == 0
    assert seen == [expected]
    with pytest.raises(SystemExit):
        main(
            ["--suite", str(suite_path), "--revision", _REVISION, "--output", "-"]
            + ["--validate", "first"]
        )


def test_run_suite_binds_profiler_to_case_id(tmp_path):
    suite = load_suite(_write_suite(tmp_path, _suite_payload()))
    regions = []

    class Profiler:
        @contextmanager
        def profile(self, case_id, phase, invocation_index):
            regions.append((case_id, phase, invocation_index))
            yield

    class Harness:
        def run(self, request, *, measurement_blocks, profile_invocation):
            assert measurement_blocks == 5
            with profile_invocation("graph_replay", 2):
                pass
            return _success_result(request)

    run_suite(
        suite,
        _REVISION,
        harness_factory=lambda _config: Harness(),
        environment_provider=lambda: _ENVIRONMENT,
        profiler=Profiler(),
    )

    assert regions == [("gemm.bmm/example", "graph_replay", 2)]


def test_suite_defaults_to_cold_cache_and_can_disable_it(tmp_path):
    default_suite = load_suite(_write_suite(tmp_path, _suite_payload()))
    assert default_suite.cases[0].request.cold_cache is True
    assert default_suite.cases[0].definition["cold_cache"] is True

    payload = _suite_payload()
    payload["cases"][0]["definition"]["cold_cache"] = False
    hot_suite = load_suite(_write_suite(tmp_path, payload))
    assert hot_suite.cases[0].request.cold_cache is False
    assert hot_suite.cases[0].definition["cold_cache"] is False


def test_suite_defaults_to_graph_replay_and_can_time_eagerly(tmp_path):
    default_suite = load_suite(_write_suite(tmp_path, _suite_payload()))
    assert default_suite.cases[0].request.timing_mode == "graph_replay"
    # Graph-replay definitions keep their identity across revisions.
    assert "timing_mode" not in default_suite.cases[0].definition

    payload = _suite_payload()
    payload["cases"][0]["definition"]["timing_mode"] = "eager"
    eager_suite = load_suite(_write_suite(tmp_path, payload))
    assert eager_suite.cases[0].request.timing_mode == "eager"
    assert eager_suite.cases[0].definition["timing_mode"] == "eager"

    payload["cases"][0]["definition"]["timing_mode"] = "graph"
    with pytest.raises(SuiteConfigError, match="timing_mode"):
        load_suite(_write_suite(tmp_path, payload))


def test_gfx950_dsv41_dep8_wo_a_suite_covers_the_served_rows():
    """wo_a at DEP8: 8 groups of K 4,096 -> N 1,024 at the decode rows (6 a request
    at 64-100 requests) in graph replay and the Mix rows in graph replay and
    eagerly, in every form, with the wo_b input quantize, and the quantizes alone."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-wo-a.json")

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-wo-a"
    projections = [
        c for c in suite.cases if c.request.mode == "grouped_bf16_projection"
    ]
    quantizes = [c for c in suite.cases if c.request.mode == "fp8_with_scale"]
    assert len(projections) == 5 * 4 + 2 * 5 * 2
    assert len(quantizes) == 2 * (4 + 2 + 2)
    for case in projections:
        parameters = case.request.parameters
        shape = (parameters["groups"], parameters["N"], parameters["K"])
        assert shape == (8, 1024, 4096)
        assert parameters["x_token_stride"] == 8 * 4096
        decode = parameters["M"] in (384, 450, 504, 600)
        assert decode or parameters["M"] in (22408, 31083)
        assert not (decode and case.request.timing_mode == "eager")
    assert {
        (c.request.parameters["form"], c.request.parameters["quantize_output"])
        for c in projections
    } == {
        ("registered", False),
        ("copy", False),
        ("direct", False),
        ("registered", True),
        ("direct", True),
    }
    assert {c.request.parameters["K"] for c in quantizes} == {8192, 32768}
    assert not [c for c in suite.cases if c.request.mode == "grouped_fp8_projection"]


def test_gfx950_dsv41_dep8_wo_a_fuse_times_each_sequence_at_each_row():
    """wo_a's served BF16 sequence, the FP8 switch's (input quantize, grouped
    GEMM, MXFP8 epilogue), its GEMM alone and its input quantize alone, and
    the attention before it with BF16 rows or the FP8 wo_a's group-32 input
    (out_group32), one case each at the DEP8 decode rows (graph replay) and
    the Mix rows (eager, with graph-replay twins of the GEMM sequences for
    their kernels' times), so a case filter can pick one row."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-wo-a-fuse.json")
    assert suite.suite_id == "amd-gfx950-dsv41-dep8-wo-a-fuse"
    seen = set()
    swept = {}
    for case in suite.cases:
        parameters = case.request.parameters
        if "-sweep-" in case.id:
            # The served rows between the four: BF16 served against the FP8
            # GEMM with its epilogue (what the fused input leaves of the switch).
            mix = "-sweep-mix-" in case.id
            assert parameters["M"] > 1024 if mix else 257 <= parameters["M"] <= 1024
            assert (case.request.timing_mode == "eager") == mix
            assert parameters["quantize_output"]
            assert not parameters.get("quantize_input", False)
            kind = case.request.mode
            swept.setdefault((mix, kind), set()).add(parameters["M"])
            continue
        if case.request.family == "attention":
            m = int(case.id.split("-m")[1].split("-")[0])
            if m > 1024:
                assert case.request.mode == "dsv41_dense_prefill"
                assert parameters["qo_rope"] == "fused"
                assert parameters["kv_dtype"] == "fp8"
                tokens = sum(
                    int(r.split(":")[1]) for r in parameters["requests"].split(",")
                )
                assert tokens == m
            else:
                assert case.request.mode == "dsv41_selected_attention"
                assert parameters["query_rope"] == "fused"
                assert parameters["cache_format"] == "e4m3"
                assert parameters["live_rows"] == parameters["query_rows"] == m
            group32 = parameters.get("out_group32", False)
            assert ("group32" in case.id) == group32
            seen.add((m, "attn-group32" if group32 else "attn-bf16"))
            assert (case.request.timing_mode == "eager") == (m > 1024)
            continue
        m = parameters["M"]
        assert f"-m{m}-" in case.id
        # Mix rows run eagerly, as served; a -graph twin gives their kernels.
        graph = case.id.endswith("-graph")
        assert graph <= (m > 1024)
        assert (case.request.timing_mode == "eager") == (m > 1024 and not graph)
        if case.request.mode == "fp8_with_scale":
            assert parameters["K"] == 32768
            assert (parameters["group_size"], parameters["scale_encoding"]) == (
                32,
                "ue8m0",
            )
            seen.add((m, "input-quant"))
            continue
        assert (parameters["groups"], parameters["N"], parameters["K"]) == (
            8,
            1024,
            4096,
        )
        assert parameters["quantize_output"]
        if case.request.mode == "grouped_bf16_projection":
            assert parameters["form"] == "registered"
            seen.add((m, "served-bf16"))
        else:
            seen.add((m, "fp8-switch" if parameters["quantize_input"] else "fp8-gemm"))
    decode = {257, 320, 384, 512, 513, 640, 768, 769, 896, 1024}
    for kind in ("grouped_bf16_projection", "grouped_fp8_projection"):
        assert swept[(False, kind)] == decode
        assert swept[(True, kind)] == {8192, 16384}
    assert seen == {
        (m, s)
        for m in (450, 592, 22408, 32768)
        for s in (
            "served-bf16",
            "fp8-gemm",
            "fp8-switch",
            "input-quant",
            "attn-bf16",
            "attn-group32",
        )
    }


def test_benchmark_exception_is_result_data_and_later_cases_run(tmp_path):
    cases = [
        {
            "id": "gemm.bmm/fails",
            "comparison_epoch": 1,
            "definition": _definition(seed=42),
            "policy": _policy(),
        },
        {
            "id": "gemm.bmm/succeeds",
            "comparison_epoch": 1,
            "definition": _definition(seed=43),
            "policy": _policy(),
        },
    ]
    suite = load_suite(_write_suite(tmp_path, _suite_payload(cases)))

    class Harness:
        def run(self, request, *, measurement_blocks):
            assert measurement_blocks == 5
            if request.seed == 42:
                raise RuntimeError("launch failed")
            return _success_result(request)

    payload = run_suite(
        suite,
        _REVISION,
        harness_factory=lambda _config: Harness(),
        environment_provider=lambda: _ENVIRONMENT,
    )

    assert [case["result"]["status"] for case in payload["cases"]] == [
        "execution_failure",
        "success",
    ]
    assert payload["cases"][0]["result"]["error_message"] == "launch failed"


def test_harness_failure_result_is_preserved(tmp_path):
    suite = load_suite(_write_suite(tmp_path, _suite_payload()))

    class Harness:
        def run(self, request, *, measurement_blocks):
            assert measurement_blocks == 5
            result = _success_result(request)
            return KernelBenchmarkResult(
                **{
                    **result.to_dict(),
                    "status": BenchmarkStatus.CAPTURE_FAILURE,
                    "samples_us": (),
                    "median_us": None,
                    "error_phase": "capture",
                    "error_type": "RuntimeError",
                    "error_message": "capture failed",
                }
            )

    payload = run_suite(
        suite,
        _REVISION,
        harness_factory=lambda _config: Harness(),
        environment_provider=lambda: _ENVIRONMENT,
    )

    result = payload["cases"][0]["result"]
    assert result["status"] == "capture_failure"
    assert result["error_phase"] == "capture"
    assert result["error_message"] == "capture failed"


def test_environment_mismatch_produces_complete_results_without_timing(tmp_path):
    suite = load_suite(_write_suite(tmp_path, _suite_payload()))
    factory_called = False

    def harness_factory(_config):
        nonlocal factory_called
        factory_called = True
        raise AssertionError("must not construct a harness")

    payload = run_suite(
        suite,
        _REVISION,
        harness_factory=harness_factory,
        environment_provider=lambda: {
            "vendor": "nvidia",
            "arch": "9.0",
            "device_name": "other accelerator",
        },
    )

    assert factory_called is False
    result = payload["cases"][0]["result"]
    assert result["status"] == "environment_invalid"
    assert result["cold_cache"] is True
    assert payload["environment"]["vendor"] == "nvidia"
    assert payload["environment"]["arch"] == "9.0"
    assert "required 'amd'" in result["error_message"]


def test_builtin_harness_factory_passes_explicit_dependencies(tmp_path, monkeypatch):
    config = load_suite(_write_suite(tmp_path, _suite_payload())).timer
    expected = object()

    def fake_harness(timer, *, platform_provider):
        assert isinstance(timer, benchmark_ci.GraphTimer)
        assert timer.config is config
        assert platform_provider is benchmark_ci.current_platform
        return expected

    monkeypatch.setattr(benchmark_ci, "KernelBenchmarkHarness", fake_harness)

    assert benchmark_ci._create_harness(config) is expected


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda payload: payload.update(schema_version=2), "unsupported"),
        (lambda payload: payload.update(cases=[]), "non-empty"),
        (
            lambda payload: payload["timer"].update(calls_per_graph=1),
            "calls_per_graph was removed",
        ),
        (
            lambda payload: payload["cases"][0].update(measurement_blocks=4),
            "measurement_blocks",
        ),
        (
            lambda payload: payload["cases"][0]["policy"].update(
                max_regression_absolute_us=0.4
            ),
            "at least the suite's min_regression_absolute_us",
        ),
        (
            lambda payload: payload.pop("min_regression_absolute_us"),
            "min_regression_absolute_us",
        ),
        (
            lambda payload: payload["cases"][0]["policy"].update(max_relative_mad=0.05),
            "max_relative_mad was removed",
        ),
        (
            lambda payload: payload["cases"][0]["definition"].pop("seed"),
            "seed",
        ),
        (
            lambda payload: payload["cases"][0]["definition"].update(cold_cache="yes"),
            "cold_cache",
        ),
        (
            lambda payload: payload["cases"][0].update(comparison_epoch=0),
            "comparison_epoch",
        ),
    ],
)
def test_load_suite_rejects_invalid_invariant_family(tmp_path, mutate, match):
    payload = _suite_payload()
    mutate(payload)

    with pytest.raises(SuiteConfigError, match=match):
        load_suite(_write_suite(tmp_path, payload))


def test_load_suite_rejects_duplicate_case_ids(tmp_path):
    case = _suite_payload()["cases"][0]
    payload = _suite_payload([case, dict(case)])

    with pytest.raises(SuiteConfigError, match="duplicate case IDs"):
        load_suite(_write_suite(tmp_path, payload))


def test_load_suite_ignores_unknown_fields(tmp_path):
    payload = _suite_payload()
    payload["note"] = "future suite metadata"
    payload["environment"]["runner"] = "self-hosted"
    payload["timer"]["future_timer_option"] = True
    payload["cases"][0]["note"] = "future case metadata"
    payload["cases"][0]["definition"]["note"] = "future definition metadata"
    payload["cases"][0]["policy"]["note"] = "future policy metadata"

    suite = load_suite(_write_suite(tmp_path, payload))

    assert suite.suite_id == "unit-amd-gfx950"
    assert suite.cases[0].policy == _policy()


def test_main_returns_nonzero_for_invalid_suite(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as raised:
        main(["--suite", str(path), "--revision", _REVISION, "--output", "-"])

    assert raised.value.code == 2


def test_main_writes_successful_run_document(tmp_path, monkeypatch):
    suite_path = _write_suite(tmp_path, _suite_payload())
    output_path = tmp_path / "output" / "result.json"
    expected = {"schema_version": 1, "cases": []}

    def fake_run_suite(
        _suite,
        _revision,
        *,
        harness_factory,
        environment_provider,
        profiler,
    ):
        assert harness_factory is benchmark_ci._create_harness
        assert environment_provider is benchmark_ci._collect_environment
        assert profiler is None
        return expected

    monkeypatch.setattr(benchmark_ci, "run_suite", fake_run_suite)
    monkeypatch.setenv("TOKENSPEED_KERNEL_BENCHMARK_PROFILER", "none")

    exit_code = main(
        [
            "--suite",
            str(suite_path),
            "--revision",
            _REVISION,
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert json.loads(output_path.read_text(encoding="utf-8")) == expected


def test_main_replays_a_hipblaslt_tuned_file_and_records_it(tmp_path, monkeypatch):
    suite_path = _write_suite(tmp_path, _suite_payload())
    tuned_path = tmp_path / "tuned.csv"
    tuned_path.write_text("Validator,PT_VERSION,2.15.0\n", encoding="utf-8")
    output_path = tmp_path / "result.json"
    loaded = []

    def fake_load(path):
        loaded.append(path)
        return True

    def fake_run_suite(
        _suite, _revision, *, harness_factory, environment_provider, profiler
    ):
        return {"environment": environment_provider(), "cases": []}

    from tokenspeed_kernel.ops.gemm._hipblaslt import tuning

    monkeypatch.setattr(tuning, "load_hipblaslt_tuned_solutions", fake_load)
    monkeypatch.setattr(
        torch.cuda.tunable, "get_results", lambda: [("op", "p", "s", 1.0)]
    )
    monkeypatch.setattr(benchmark_ci, "_collect_environment", lambda: {"arch": "9.5"})
    monkeypatch.setattr(benchmark_ci, "run_suite", fake_run_suite)
    monkeypatch.setenv("TOKENSPEED_KERNEL_BENCHMARK_PROFILER", "none")

    exit_code = main(
        [
            "--suite",
            str(suite_path),
            "--revision",
            _REVISION,
            "--output",
            str(output_path),
            "--hipblaslt-tuned-file",
            str(tuned_path),
        ]
    )

    assert exit_code == 0
    assert loaded == [str(tuned_path)]
    environment = json.loads(output_path.read_text(encoding="utf-8"))["environment"]
    assert environment["arch"] == "9.5"
    assert environment["hipblaslt_tuned_file"] == {
        "path": str(tuned_path),
        "sha256": hashlib.sha256(tuned_path.read_bytes()).hexdigest(),
        "rows": 1,
    }


def test_main_refuses_a_tuned_file_the_loader_skips(tmp_path, monkeypatch):
    suite_path = _write_suite(tmp_path, _suite_payload())
    from tokenspeed_kernel.ops.gemm._hipblaslt import tuning

    monkeypatch.setattr(tuning, "load_hipblaslt_tuned_solutions", lambda path: False)
    monkeypatch.setattr(
        benchmark_ci, "run_suite", lambda *a, **k: pytest.fail("ran untuned")
    )
    with pytest.raises(SystemExit) as raised:
        main(
            [
                "--suite",
                str(suite_path),
                "--revision",
                _REVISION,
                "--output",
                "-",
                "--hipblaslt-tuned-file",
                str(tmp_path / "other-stack.csv"),
            ]
        )
    assert raised.value.code == 2


def test_gfx950_dsv41_woa_tiles_suite_sweeps_the_eight_group_wo_a():
    """The eight-group wo_a's grouped MXFP8 quantizing GEMM at H1's launched
    decode rows from one attention split (150-636): the served table's tile
    and nine forced decode-kernel candidates (decode_config), cold cache and
    validated, one case a row and tile (its ID names both, as
    kernel_spans.py --kwin-woa reads them)."""
    suite = load_suite(_AMD_SUITES / "gfx950-dsv41-dep8-woa-tiles.json")

    assert suite.suite_id == "amd-gfx950-dsv41-dep8-woa-tiles"
    rows = [150, 180, 210, 240, 288, 426, 468, 486, 510, 522, 558, 594, 636]
    assert len(suite.cases) == len(rows) * 10
    configs = set()
    for case in suite.cases:
        request = case.request
        assert (request.family, request.mode) == (
            "gemm",
            "grouped_mxfp8_projection_fp8",
        )
        assert request.parameters["groups"] == 8
        assert (request.parameters["N"], request.parameters["K"]) == (1024, 4096)
        assert request.parameters["M"] in rows
        assert request.parameters["validation"] == {"runs": 1}
        assert request.cold_cache is True
        assert f"-m{request.parameters['M']}-n1024-k4096" in case.id
        config = request.parameters.get("decode_config")
        if config is not None:
            assert len(config) == 8 and 1024 % config[1] == 0 and 4096 % config[2] == 0
            configs.add(tuple(config))
    assert len(configs) == 9


def test_result_retains_only_observed_launch(tmp_path):
    request = load_suite(_write_suite(tmp_path, _suite_payload())).cases[0].request
    result = _success_result(request)
    observed = {}
    result.parameters["observed_launch"] = observed
    assert "observed_launch" not in benchmark_ci._result_payload(result)
    observed.update(phase="graph_capture", arm=True, wo_b96=False, splits=3)
    payload = benchmark_ci._result_payload(result)
    assert json.loads(json.dumps(payload))["observed_launch"] == observed
    assert "parameters" not in payload
