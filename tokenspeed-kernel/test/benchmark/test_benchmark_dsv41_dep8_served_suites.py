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

"""Check the DeepSeek V4.1 DEP8 suites against their maker and generators.

The original final build can resolve its own registrations, but the suites
for ports onto main need a tree with those ports. Keep the two sets of
registration and generator checks in sync.
"""

from __future__ import annotations

import importlib.util
import statistics
from pathlib import Path

import pytest
from tokenspeed_kernel.benchmark.ci import load_suite
from tokenspeed_kernel.benchmark.harness import (
    _BENCHMARK_GENERATORS,
    BenchmarkCaseError,
    _load_builtin_generators,
)

_AMD = Path(__file__).parents[2] / "benchmarks" / "amd"
_AREAS = (
    "decode-attention",
    "prefill-attention",
    "decode-indexer",
    "prefill-indexer",
    "dense-gemm",
    "mhc",
    "wo-a",
    "router",
)
# Expanded cases per suite (the final suites' include the reused dep8 files).
_CASES = {
    ("main", "decode-attention"): 32,
    ("main", "prefill-attention"): 15,
    ("main", "decode-indexer"): 21,
    ("main", "prefill-indexer"): 15,
    ("main", "dense-gemm"): 163,
    ("main", "mhc"): 30,
    ("main", "wo-a"): 20,
    ("main", "router"): 28,
    ("final", "decode-attention"): 32,
    ("final", "prefill-attention"): 24,
    ("final", "decode-indexer"): 36,
    ("final", "prefill-indexer"): 15,
    ("final", "dense-gemm"): 37 + 174,
    ("final", "mhc"): 8 + 110,
    # The port of T2 onto main: 7 grouped GEMM rows, 9 MXFP8-output attentions
    # over E4M3 rows and their 9 BF16-output twins.
    ("final", "wo-a"): 7 + 9 + 9,
    ("final", "router"): 8 + 24,
}
# Registrations of the DEP8 final build's kernels and the trees that carry
# them: the eight-wave selected attention's op (the final build's tree and the
# attention's port onto main) and walk32 (the final build's tree and the
# indexer's port onto main).
_FINAL_BUILD_KERNELS = {
    "gluon_dsv41_selected_attention_qo_rope_gfx950": "eight_wave",
    "gluon_dsv41_index_topk_walk32_gfx950": "walk32",
}
# Variants a final suite adds beside a case named as its main twin.
_VARIANT_SUFFIXES = ("-walk32", "-pr5091", "-e4m3")
# Case kinds the generators have no correctness reference for (the reason is
# the generator's refusal): main's cache gathers and its standalone q norm.
_UNCHECKED_MAIN = {
    ("dsv41_cache_gather", None),
    ("dsv41_rmsnorm_quantize_fp8_group32_swa_scatter", "q_norm"),
}


def _tree_has(kernel: str) -> bool:
    """Whether this tree carries ``kernel``: ``"eight_wave"`` the eight-wave
    FP8 selected attention (the final build's tree, or main with its port),
    ``"walk32"`` the walk32 indexer (the final build's tree, or main with its
    port)."""
    import importlib

    module, name = {
        "eight_wave": ("selected_waves", "gluon_dsv41_selected_attention_waves_gfx950"),
        "walk32": ("indexer_walk32", "gluon_dsv41_index_walk32_gfx950"),
    }[kernel]
    try:
        owner = importlib.import_module(
            f"tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.{module}"
        )
    except ImportError:
        return False
    return hasattr(owner, name)


def _final_build_tree() -> bool:
    """Whether this is the DEP8 final build's tree (not main, nor main with
    the ports of its kernels): it has the final build's ``group32`` module,
    which main and the ports lack (walk32 and the eight-wave attention are
    on main with the ports too)."""
    return (
        importlib.util.find_spec(
            "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.group32"
        )
        is not None
    )


def _ported(area: str) -> bool:
    """Whether ``area``'s final suite is for a port onto main (the attention's
    ``PORT_AREAS``, the indexer's ``PORTED_AREAS`` or wo_a's
    ``PORT_DESCRIPTIONS``)."""
    maker = _maker()
    return (
        area in maker.PORT_AREAS
        or area in maker.PORTED_AREAS
        or area in maker.PORT_DESCRIPTIONS
    )


def _has_walk32() -> bool:
    """Whether this tree has the walk32 / two-level indexer (the final
    build's, or its port onto main)."""
    try:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (  # noqa: F401
            indexer_walk32,
        )
    except ImportError:
        return False
    return True


def _maker():
    """Load a fresh maker because --shapes and tolerance options change its globals."""
    path = _AMD / "gfx950" / "dsv41_flash" / "dep8_served_cases.py"
    spec = importlib.util.spec_from_file_location("dep8_served_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dep8_served_files_are_what_the_maker_writes() -> None:
    maker = _maker()
    assert maker.main(["--check"]) == 0
    # 8 areas x 2 sides x (suite, case file), 3 edge suites with theirs,
    # N4b's prefill-indexer suite with its and D1r's wo-a-prompt suite with its.
    assert len(maker.outputs()) == 32 + 6 + 2 + 2


def test_dep8_main_selected_attention_takes_the_served_tolerance() -> None:
    """main's selected attention carries SERVED_TOLERANCE's BF16 bound (r2-kref:
    the generator's own 0.004 / 0.008 fails main's kernel at every served
    case); --no-served-tolerance gives back the generator's own bound."""
    maker = _maker()
    bf16 = {"runs": 1, "atol": 0.0625, "rtol": 0.016}
    assert maker.SERVED_TOLERANCE == {
        "bf16": bf16,
        "mxfp8": {"runs": 1, "atol": 0.25, "rtol": 0.075},
    }
    suite = load_suite(_AMD / "gfx950-dsv41-dep8-main-decode-attention.json")
    selected = [c for c in suite.cases if c.request.mode == "dsv41_selected_attention"]
    assert len(selected) == 24
    for case in selected:
        assert case.request.parameters["validation"] == bf16, case.id
    others = [c for c in suite.cases if c.request.mode != "dsv41_selected_attention"]
    for case in others:
        assert case.request.parameters.get("validation") in (None, {"runs": 1})
    maker._SERVED["on"] = False
    old = maker.decode_attention("main").cases
    assert all(
        c["definition"]["parameters"]["validation"] == {"runs": 1}
        for c in old
        if c["definition"]["mode"] == "dsv41_selected_attention"
    )


def test_dep8_maker_writes_under_out_with_or_without_validation(tmp_path) -> None:
    """--out DIR writes the same files under DIR; --no-validation (only with
    --out) drops every case's validation and keeps everything else."""
    import json

    maker = _maker()
    assert maker.main(["--out", str(tmp_path / "with")]) == 0
    for relative, text in maker.outputs().items():
        assert (tmp_path / "with" / relative).read_text() == text
    assert maker.main(["--check", "--out", str(tmp_path / "with")]) == 0
    assert maker.main(["--check", "--out", str(tmp_path / "absent")]) == 1
    assert not (tmp_path / "absent").exists()
    assert maker.main(["--out", str(tmp_path / "noval"), "--no-validation"]) == 0
    validated = 0
    for relative, text in maker.outputs().items():
        written = json.loads((tmp_path / "noval" / relative).read_text())
        want = json.loads(text)
        if "cases" not in want or relative.endswith(".json") and "suite_id" in want:
            assert written == want
            continue
        for got, case in zip(written["cases"], want["cases"]):
            parameters = dict(case["definition"]["parameters"])
            validated += parameters.pop("validation", None) is not None
            assert got["definition"]["parameters"] == parameters
            assert {k: v for k, v in got.items() if k != "definition"} == {
                k: v for k, v in case.items() if k != "definition"
            }
    assert validated > 0
    with pytest.raises(SystemExit):
        maker.main(["--no-validation"])


def test_dep8_maker_writes_another_hours_shapes(tmp_path) -> None:
    """--shapes FILE (only with --out) writes the suites at FILE's served
    shapes (SHAPES_RULE): its rows, graph rows, contexts and GEMM rows in the
    case IDs and parameters, every suite's description naming FILE, the
    suites loading; a key it does not know, a wrong kind or a missing name is
    a usage error; and the tree's own suites are left as they are."""
    import hashlib
    import json

    contexts = {
        "5": [1000, 2000, 3000, 4000, 5000],
        "7": [100 * k + 50 for k in range(1, 8)],
    }
    shapes = {
        "name": "test-hour",
        "source": "a test",
        "DECODE_ROWS": [["p50", 5, 6], ["p90", 7, 9]],
        "MIX_DECODE_ROWS": 7,
        "SERVED_CONTEXTS": contexts,
        "UNIFORM_CONTEXT": 4321,
        "DECODE_M": [468, 558],
        "MHC_DECODE_M": [468],
        "WO_A_DECODE_M": [120, 558],
        "EDGE_DENSE_M": [120, 240],
        "DENSE_MIX_M": [16384, 22408, 32767],
    }
    path = tmp_path / "shapes.json"
    path.write_text(json.dumps(shapes))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    maker = _maker()
    assert maker.main(["--shapes", str(path), "--out", str(tmp_path / "out")]) == 0
    amd = tmp_path / "out"
    note = f"Shapes: test-hour (a test; --shapes shapes.json, SHA-256 {sha})."
    for suite in amd.glob("gfx950-dsv41-dep8-*.json"):
        assert json.loads(suite.read_text())["description"].endswith(note), suite
    dense = load_suite(amd / "gfx950-dsv41-dep8-main-dense-gemm.json")
    rows = {c.request.parameters["M"] for c in dense.cases if c.request.mode == "mm"}
    assert {468, 558, 32768} <= rows and not rows & {426, 492, 570}
    # DENSE_MIX_M: further prompt rows, eager, at the projections timed at
    # MIX_M only (beside main's graph-timed 22,408-row twin)
    eager = {
        (c.id.split("/")[-1].split("-m")[0], c.request.parameters["M"])
        for c in dense.cases
        if c.request.mode == "mm" and c.id.endswith("-eager")
    }
    mixed = {name for name, _n, _k, mix in maker.PROJECTIONS if mix}
    assert eager == {(n, m) for n in mixed for m in (16384, 22408, 32767, 32768)}
    tree_dense = load_suite(_AMD / "gfx950-dsv41-dep8-main-dense-gemm.json")
    assert not {
        c.request.parameters["M"] for c in tree_dense.cases if c.request.mode == "mm"
    } & {16384, 32767}
    edge = load_suite(amd / "gfx950-dsv41-dep8-edge-dense-gemm.json")
    assert {c.request.parameters["M"] for c in edge.cases} == {120, 240}
    woa = load_suite(amd / "gfx950-dsv41-dep8-main-wo-a.json")
    assert {c.request.parameters["M"] for c in woa.cases} >= {120, 558}
    attention = load_suite(amd / "gfx950-dsv41-dep8-final-decode-attention.json")
    served = {
        c.id: c.request.parameters
        for c in attention.cases
        if c.id.endswith("-served") or "-served_" in c.id
    }
    assert any("/p50-b5-g6-csa2-served" in i for i in served)
    for i, p in served.items():
        if "/p90-b7-g9-" in i:
            assert p["context_lengths"] == ",".join(map(str, contexts["7"]))
            assert p["graph_batch"] == 9
    uniform = [c for c in attention.cases if "-uniform" in c.id]
    assert uniform and all(
        c.request.parameters["context_length"] == 4321 for c in uniform
    )
    # the tree's own suites stay as the maker writes them without --shapes
    assert _maker().main(["--check"]) == 0
    for bad in (
        {**shapes, "NOT_A_SHAPE": [1]},
        {**shapes, "DECODE_M": [0]},
        {**shapes, "DENSE_MIX_M": []},
        {**shapes, "DECODE_ROWS": [["p50", 6, 5]]},
        {**shapes, "SERVED_CONTEXTS": {"5": [1, 2]}},
        {k: v for k, v in shapes.items() if k != "name"},
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            _maker().main(["--shapes", str(path), "--out", str(tmp_path / "bad")])
    with pytest.raises(SystemExit):
        _maker().main(["--shapes", str(path)])


def _suite_registry():
    from tokenspeed_kernel.registry import KernelRegistry, load_builtin_kernels

    _load_builtin_generators()
    load_builtin_kernels()
    return KernelRegistry.get()


@pytest.mark.parametrize("side", ["main", "final"])
@pytest.mark.parametrize("area", _AREAS)
def test_dep8_served_suite_loads_and_resolves(side: str, area: str) -> None:
    if side == "main" and _final_build_tree():
        pytest.skip("main's suites name main's registrations")
    if side == "final" and _final_build_tree() and _ported(area):
        pytest.skip("the ported areas' final suites are for the ports onto main")
    suite = load_suite(_AMD / f"gfx950-dsv41-dep8-{side}-{area}.json")
    assert suite.suite_id == f"amd-gfx950-dsv41-dep8-{side}-{area}"
    assert len(suite.cases) == _CASES[(side, area)]
    maker = _maker()
    registry = _suite_registry()
    for case in suite.cases:
        request = case.request
        assert (request.family, request.mode) in _BENCHMARK_GENERATORS, case.id
        name = request.registration
        if name is not None:
            if side == "final" and name in _FINAL_BUILD_KERNELS:
                resolved = registry.get_by_name(name) is not None
                assert resolved == _tree_has(_FINAL_BUILD_KERNELS[name]), name
            else:
                assert registry.get_by_name(name) is not None, (case.id, name)
        if side == "final" and area in maker.PORTED_AREAS:
            # The port's cases: main's reference, and decode's request
            # metadata (the runtime's call).
            assert request.parameters.get("validation") is not None, case.id
            if request.parameters.get("shared_table") is not True:
                assert request.parameters.get("request_metadata") is True, case.id
        kind = (request.mode, request.parameters.get("part"))
        has_reference = request.parameters.get("validation") is not None
        if side == "main":
            assert has_reference != (kind in _UNCHECKED_MAIN), case.id
            assert name is None or "walk32" not in name and "qo_rope" not in name
        elif area in maker.PORT_AREAS:
            # Every port case is checked but the cache gathers and the q
            # norm's share, as main's twins.
            assert has_reference != (kind in _UNCHECKED_MAIN), case.id


def test_dep8_served_contexts_follow_the_served_distribution() -> None:
    """The per-row contexts are the hour's decode-step quantiles: means near
    173,158 and medians near 134,140 (r5-hours-h1)."""
    maker = _maker()
    for rows, contexts in maker.SERVED_CONTEXTS.items():
        assert len(contexts) == rows and contexts == sorted(contexts)
        assert abs(statistics.mean(contexts) - 173158) < 0.01 * 173158
        assert abs(statistics.median(contexts) - 134140) < 0.01 * 134140
    windows = maker.PREFILL_WINDOWS
    for requests in (windows["p1"], windows["p2"]):
        chunks = [int(item.split(":")[1]) for item in requests.split(",")]
        assert sum(chunks) == 32400 and max(chunks) <= 8192


def test_dep8_main_and_final_suites_pair_their_served_shapes() -> None:
    """Every final new case's shape has a main case of the same name, so the
    two trees are timed at the same shapes (the reused files aside). The
    wo-a port's MXFP8-output attentions and their BF16-output twins over
    E4M3 rows pair with main's BF16 decode attentions by shape (the two
    port cases' difference is the epilogue's cost)."""
    maker = _maker()
    attention = load_suite(_AMD / "gfx950-dsv41-dep8-main-decode-attention.json")
    attention_names = {c.id.split("/", 1)[1] for c in attention.cases}
    for area in _AREAS:
        key = area.replace("-", "_")
        main = load_suite(_AMD / f"gfx950-dsv41-dep8-main-{area}.json")
        seeds = {case.id.split("/", 1)[1]: case.request.seed for case in main.cases}
        final = maker.AREAS[area][0]("final")
        for case in final.cases:
            name = case["id"].split("/", 1)[1]
            for suffix in _VARIANT_SUFFIXES:
                name = name.removesuffix(suffix)
            twins = seeds.keys()
            if area == "wo-a" and case["definition"]["mode"] == (
                "dsv41_selected_attention"
            ):
                # The MXFP8-output attentions (-mxfp8) and their BF16-output
                # twins over E4M3 rows (-e4m3, stripped above).
                name = name.removesuffix("-mxfp8")
                twins = attention_names
            assert name in twins, (key, name)
            if area in maker.PORTED_AREAS:
                # A port case times its main twin's inputs.
                assert case["definition"]["seed"] == seeds[name], (key, name)
    # The ports' attention suites pair one to one with main's (each variant
    # beside its twin).
    for area in maker.PORT_AREAS:
        main = load_suite(_AMD / f"gfx950-dsv41-dep8-main-{area}.json")
        final = load_suite(_AMD / f"gfx950-dsv41-dep8-final-{area}.json")
        twins = {
            case.id.split("/", 1)[1]
            for case in final.cases
            if not case.id.endswith(_VARIANT_SUFFIXES)
        }
        assert twins == {case.id.split("/", 1)[1] for case in main.cases}, area


def test_dep8_dense_gemm_pairs_every_main_case_with_a_final_twin() -> None:
    """--pairs dense-gemm: each of main's 163 cases has its final twin (the
    same shape name, or the final build's -served router GEMM case), so the
    port's final-* run is timed at main's rows; the reused dep8_dense's forced
    decode configs (28) and router GEMM variants (20) have no twin."""
    paired, alone = _maker().pairs("dense-gemm")
    main = load_suite(_AMD / "gfx950-dsv41-dep8-main-dense-gemm.json")
    final = load_suite(_AMD / "gfx950-dsv41-dep8-final-dense-gemm.json")
    assert len(paired) == len(main.cases) == 163
    assert len(paired) + len(alone) == len(final.cases) == 211
    assert len({f for _, f in paired}) == len(paired)
    for main_id, final_id in paired:
        name = main_id.split("/", 1)[1]
        assert final_id.split("/", 1)[1] in (name, f"{name}-served"), main_id
    assert sum("-decode-cfg-" in case_id for case_id in alone) == 28
    assert sum("/router-" in case_id for case_id in alone) == 20


def test_dep8_port_switches_are_this_trees_switches() -> None:
    """--port-switches dense-gemm names the forcing switch of the MXFP8 decode
    and large-tile kernels' DEP8 region table (dep8_regions.py)."""
    if _final_build_tree():
        pytest.skip("the final build's tree has the changes on, without these switches")
    maker = _maker()
    mxfp8 = (
        Path(__file__).parents[2].parent
        / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8"
    )
    source = "".join(
        (mxfp8 / name).read_text() for name in ("decode.py", "mm.py", "dep8_regions.py")
    )
    switches = maker.PORT_SWITCHES["dense-gemm"]
    assert len(switches) == 1
    for switch in switches:
        name, value = switch.split("=")
        assert f'"{name}"' in source, name
        assert value == "1", switch
    assert maker.main(["--port-switches", "dense-gemm"]) == 0


class _Selected(Exception):
    """Raised in place of kernel selection: the case passed every check its
    generator makes before it selects."""


def _stop_at_selection(monkeypatch, *, include_moe_and_residual):
    from tokenspeed_kernel.benchmark.generators import dsv41, gemm, quantization

    def selected(*_args, **_kwargs):
        raise _Selected

    selectors = {
        dsv41: "_select",
        gemm: "_select_registration",
        quantization: "select_kernel",
    }
    if include_moe_and_residual:
        from tokenspeed_kernel.benchmark.generators import moe, residual

        selectors.update({moe: "_selected_spec", residual: "select_kernel"})
    for module, selector in selectors.items():
        monkeypatch.setattr(module, "load_builtin_kernels", lambda: None, raising=False)
        monkeypatch.setattr(module, selector, selected)
    _load_builtin_generators()


def _check_generator_parameters(case):
    """Reject a case error and return the exception for the suite-specific check."""
    request = case.request
    generator = _BENCHMARK_GENERATORS[(request.family, request.mode)]
    with pytest.raises((_Selected, RuntimeError)) as caught:
        generator(request, None)
    assert not isinstance(caught.value, BenchmarkCaseError), (case.id, caught.value)
    return caught.value


@pytest.mark.parametrize("side", ["main", "final"])
@pytest.mark.parametrize("area", _AREAS)
def test_dep8_served_cases_pass_their_generators_checks(
    monkeypatch: pytest.MonkeyPatch, side: str, area: str
) -> None:
    """Each case reaches kernel selection (or the device) in its generator:
    no parameter is refused as invalid, unknown or not applicable before it.
    On the final build's tree this runs the final build's generators."""
    if side == "main" and _final_build_tree():
        pytest.skip("main's suites run main's generators")
    if side == "final" and _final_build_tree() and _ported(area):
        pytest.skip("the ported areas' final suites are for the ports onto main")
    _stop_at_selection(monkeypatch, include_moe_and_residual=True)
    suite = load_suite(_AMD / f"gfx950-dsv41-dep8-{side}-{area}.json")
    for case in suite.cases:
        error = _check_generator_parameters(case)
        if not isinstance(error, _Selected):
            # A generator that allocates before it selects reached the device.
            assert "GPU" in str(error) or "CUDA" in str(error), (case.id, error)


def test_main_served_calls_match_this_trees_kernel_signatures() -> None:
    """The calls the main-* cases make take the arguments the generators pass:
    the decode kernel's B_preshuffled and the large tile's shuffled_B_scales,
    the rope op's query table, the fused writer's thirteen arguments, the
    prefill op, the shifted mHC join and its prepared mixer."""
    if _final_build_tree():
        pytest.skip("main's calls on main's kernels")
    import inspect

    from tokenspeed_kernel.ops import gemm as gemm_ops
    from tokenspeed_kernel.ops import residual as residual_ops
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.registry import KernelRegistry, load_builtin_kernels

    load_builtin_kernels()
    registry = KernelRegistry.get()

    def parameters(name: str) -> list[str]:
        assert registry.get_by_name(name) is not None, name
        return list(inspect.signature(registry.get_impl(name)).parameters)

    assert "B_preshuffled" in parameters("gluon_mm_mxfp8_decode_gfx950")
    assert "shuffled_B_scales" in parameters("gluon_mm_mxfp8_gfx950")
    assert parameters("gluon_dsv41_selected_attention_rope_gfx950")[-1] == (
        "query_cos_sin"
    )
    assert (
        len(parameters("triton_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter")) == 13
    )
    assert len(parameters("gluon_dsv41_selected_prefill_attention_rope_gfx950")) == 12
    for function in (
        gemm_ops.prepare_mxfp8_decode_weight,
        gemm_ops.prepare_shuffled_mxfp8_weight_scales,
        dsv41.selected_prefill_attention_rope,
        dsv41.new_index_metadata,
        residual_ops.prepare_mhc_shifted_weight,
        residual_ops.try_mhc_shifted_post_pre_norm,
        residual_ops.try_mhc_shifted_post_pre_norm_quantize_fp8,
    ):
        assert callable(function)
    assert "request_indices" in inspect.signature(dsv41.new_index_metadata).parameters


def test_ported_indexer_cases_take_the_routes_paths() -> None:
    """With both ports forced, every served decode call takes the two-level path
    (dense rows from 444, the source above one one-level tile, consumers from
    72 rows) but the dense calls of 46 requests (276 rows), which keep main's
    one-level path; and a served prefill chunk's dense and source windows too,
    but the ratio-2 windows after the 24,832- and 67,328-token prefixes
    (16,512 and 37,760 keys, below the route's 49,152 at 2,048+ rows), which
    keep the one-level path with the prefill32 scorer; the prefill consumer
    windows keep main's one-level path: the crossovers the timing has to
    cover on both sides."""
    if not _has_walk32():
        pytest.skip("this tree has no walk32 / two-level indexer")
    decisions = {
        case_id: path
        for case_id, path in _maker().route_decisions()
        if ".dep8final." in case_id
    }
    assert len(decisions) == 18 + 15
    prefix = "dsv41_flash.dep8final.dsv41_index_topk/"
    prefill32 = {
        prefix + "prefill-full-csa2-c8192-s24832",
        prefix + "prefill-full-csa2-c8192-s67328",
    }
    one_level = {
        prefix + "decode-full-csa2-p10-b46-t6-served",
        prefix + "decode-full-csa2-p10-b46-t6-uniform",
    }
    for case_id, path in decisions.items():
        if case_id in prefill32:
            assert path == "prefill32", case_id
        elif case_id in one_level or case_id.startswith(prefix + "prefill-reindex-"):
            assert path == "one-level", case_id
        else:
            assert path == "two-level", case_id


# The edge suites (E1-E3): main's served calls at the shapes the strict
# regions leave on main's path, timed with each area's forcing switches at 0
# (main) and 1 (the port).
_EDGE_CASES = {"prefill-indexer": 36, "decode-indexer": 18, "dense-gemm": 54}


@pytest.mark.parametrize("area", tuple(_EDGE_CASES))
def test_dep8_edge_suite_loads_and_resolves(area: str) -> None:
    if _final_build_tree():
        pytest.skip("the edge suites name main's registrations")
    suite = load_suite(_AMD / f"gfx950-dsv41-dep8-edge-{area}.json")
    assert suite.suite_id == f"amd-gfx950-dsv41-dep8-edge-{area}"
    assert len(suite.cases) == _EDGE_CASES[area]
    registry = _suite_registry()
    for case in suite.cases:
        request = case.request
        assert (request.family, request.mode) in _BENCHMARK_GENERATORS, case.id
        assert request.parameters.get("validation") is not None, case.id
        name = request.registration
        assert name is None or registry.get_by_name(name) is not None, case.id


def test_dep8_switches_force_each_port_on_and_off() -> None:
    """--port-switches / --main-switches give each area's forcing switch at 1
    and 0 (the indexers' are indexer_route's), the edge suites' two sides."""
    if _final_build_tree():
        pytest.skip("the final build's tree has the changes on, without these switches")
    maker = _maker()
    route = (
        Path(__file__).parents[2].parent
        / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950"
        / "attention/dsv41/indexer_route.py"
    ).read_text()
    assert maker.PORT_SWITCHES["decode-indexer"] == ("TOKENSPEED_DSV41_DECODE_INDEX=1",)
    assert maker.PORT_SWITCHES["prefill-indexer"] == (
        "TOKENSPEED_DSV41_PREFILL_INDEX=1",
    )
    assert set(maker.MAIN_SWITCHES) == set(maker.PORT_SWITCHES) >= set(_EDGE_CASES)
    for area, switches in maker.PORT_SWITCHES.items():
        names = [switch.split("=")[0] for switch in switches]
        assert maker.MAIN_SWITCHES[area] == tuple(f"{n}=0" for n in names), area
        if area.endswith("-indexer"):
            assert all(f'"{name}"' in route for name in names), area
        assert maker.main(["--main-switches", area]) == 0
        assert maker.main(["--port-switches", area]) == 0


def test_edge_indexer_cases_take_the_routes_paths() -> None:
    """With both ports forced, every edge prefill window (dense and source
    layers) runs a port path, prefill32 or two-level; the edge decode calls
    take the two-level path but the dense calls of 16-32 requests (96-192
    rows) and the source call of 16 (96 rows), which keep main's one-level
    path below the kind floors."""
    if not _has_walk32():
        pytest.skip("this tree has no walk32 / two-level indexer")
    prefix = "dsv41_flash.dep8edge.dsv41_index_topk/"
    decisions = {
        case_id: path
        for case_id, path in _maker().route_decisions()
        if case_id.startswith(prefix)
    }
    assert len(decisions) == 36 + 18
    one_level = {
        prefix + f"decode-full-csa2-b{batch}-t6-served" for batch in (16, 24, 32)
    } | {prefix + "decode-full-candidates-csa1-b16-t6-served"}
    for case_id, path in decisions.items():
        if case_id.startswith(prefix + "prefill-"):
            assert path in ("prefill32", "two-level"), case_id
        elif case_id in one_level:
            assert path == "one-level", case_id
        else:
            assert path == "two-level", case_id


# N4b's suite (r2-n4): main's served calls at the prefill windows the served
# rounds score on main's qtile path outside PREFILL_INDEX_REGIONS, timed with
# the prefill-indexer switch at 0 (main) and 1 (the port).
_N4B_CASES = 62


def test_dep8_n4b_suite_loads_and_resolves() -> None:
    if _final_build_tree():
        pytest.skip("the N4b suite names main's registrations")
    suite = load_suite(_AMD / "gfx950-dsv41-dep8-n4b-prefill-indexer.json")
    assert suite.suite_id == "amd-gfx950-dsv41-dep8-n4b-prefill-indexer"
    assert len(suite.cases) == _N4B_CASES
    registry = _suite_registry()
    for case in suite.cases:
        request = case.request
        assert (request.family, request.mode) == ("attention", "dsv41_index_topk")
        assert request.parameters["shared_table"] is True, case.id
        assert request.parameters["selection"] in ("full", "full_candidates")
        assert request.parameters.get("validation") is not None, case.id
        assert registry.get_by_name(request.registration) is not None, case.id


# r2-scr's N4b screen (port / main, range_compare.py lower) gave
# PREFILL_INDEX_REGIONS rows for these windows (kind, rows, cached tokens):
# 1,024-6,144 rows of both kinds after 262,144-800,000; dense 128-512 rows
# after 262,144-800,000 and 512 rows after 65,536; source 128-512 rows after
# 65,536-800,000. Every other N4b window stays main's (unresolved, slower, or
# the qtile controls).
def _n4b_in_rows(kind: str, rows: int, context: int) -> bool:
    if rows >= 1024:
        return context >= 262144
    if kind == "dense":
        return context >= 262144 or (rows == 512 and context == 65536)
    return context >= 65536


def test_n4b_windows_follow_the_screened_prefill_rows() -> None:
    """Every N4b window resolves (the table's own key: the layer kind, the
    window's rows and the tokens cached before it) to the port exactly where
    r2-scr's screen timed it faster and PREFILL_INDEX_REGIONS holds it, and to
    main's path everywhere else."""
    if not _has_walk32():
        pytest.skip("this tree has no walk32 / two-level indexer")
    from tokenspeed_kernel.regions import MAIN, RegionKey
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    maker = _maker()
    kinds = {"full": indexer_route.DENSE, "full_candidates": indexer_route.SOURCE}
    windows = inside = 0
    for case in maker.prefill_indexer_n4b().cases:
        p = case["definition"]["parameters"]
        rows = p["q_len_per_req"]
        kind = kinds[p["selection"]]
        context = int(p["context_lengths"]) - rows
        key = RegionKey(
            "gfx950",
            "deepseek_v41",
            f"kvp1/{kind}",
            heads=64,
            rows=rows,
            context=context,
        )
        want = indexer_route.PORT if _n4b_in_rows(kind, rows, context) else MAIN
        assert indexer_route.PREFILL_INDEX_REGIONS.lookup(key) == want, case["id"]
        windows += 1
        inside += want == indexer_route.PORT
    assert windows == _N4B_CASES
    assert inside == 54


def test_n4b_indexer_cases_take_the_routes_paths() -> None:
    """With the prefill port forced, N4b's windows take the two-level path but
    the short ones at the shortest histories: prefill32 where its corners
    reach, and main's own qtile scorer below them (the same path either way:
    the suite's control cases)."""
    if not _has_walk32():
        pytest.skip("this tree has no walk32 / two-level indexer")
    prefix = "dsv41_flash.dep8n4b.dsv41_index_topk/prefill-"
    decisions = {
        case_id[len(prefix) :]: path
        for case_id, path in _maker().route_decisions()
        if case_id.startswith(prefix)
    }
    assert len(decisions) == _N4B_CASES
    qtile = {"full-csa2-c128-s16384", "full-csa2-c256-s16384",
             "full-candidates-csa1-c128-s16384"}  # fmt: skip
    prefill32 = {"full-csa2-c128-s65536", "full-csa2-c256-s65536",
                 "full-csa2-c512-s16384", "full-csa2-c512-s65536",
                 "full-candidates-csa1-c256-s16384",
                 "full-candidates-csa1-c512-s16384"}  # fmt: skip
    for name, path in decisions.items():
        if name in qtile:
            assert path == "qtile", name
        elif name in prefill32:
            assert path == "prefill32", name
        else:
            assert path == "two-level", name


def test_dep8_d1r_suite_pairs_the_mxfp8_wo_a_at_prompt_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The D1r suite (the MXFP8 wo_a at prompt rows): at each of D1R_M the
    served pair (BF16 grouped bmm + wo_b's input quantize) beside the
    quantizing grouped MXFP8 GEMM and the large tile; the prompt tile sweep
    at MIX_M (every tile whole in N and K); each prefill window and layer
    kind's served FP8 op (both RoPEs, validated) paired by seed with its
    group-32 epilogue (no reference). Every registration resolves and every
    case passes its generator's checks."""
    if _final_build_tree():
        pytest.skip("the D1r suite names this branch's registrations")
    maker = _maker()
    suite = load_suite(_AMD / "gfx950-dsv41-dep8-d1r-wo-a-prompt.json")
    assert suite.suite_id == "amd-gfx950-dsv41-dep8-d1r-wo-a-prompt"
    rows = maker.D1R_M
    windows = len(maker.PREFILL_WINDOWS) * len(maker.RATIOS)
    assert len(suite.cases) == 4 * len(rows) + len(maker.D1R_PROMPT_TILES) + 2 * windows
    by_name = {case.id.split("/", 1)[1]: case for case in suite.cases}
    for m in rows:
        for name in (
            f"wo_a-g8-m{m}-n1024-k4096-eager",
            f"wo_b_input-m{m}-k8192-eager",
            f"wo_a-prompt-g8-m{m}-n1024-k4096-eager",
            f"wo_a-large-g8-m{m}-n1024-k4096-eager",
        ):
            assert by_name[name].request.parameters["M"] == m, name
            assert by_name[name].request.timing_mode == "eager", name
    tiles = set()
    for case in suite.cases:
        config = case.request.parameters.get("decode_config")
        if config is not None:
            assert case.request.parameters["M"] == maker.MIX_M
            assert 1024 % config[1] == 0 and 4096 % config[2] == 0
            tiles.add(tuple(config))
    assert tiles == set(maker.D1R_PROMPT_TILES)
    pairs = 0
    for name, case in by_name.items():
        if not name.endswith("-op-mxfp8"):
            continue
        twin = by_name[name.removesuffix("-mxfp8")]
        assert case.request.seed == twin.request.seed
        mxfp8, bf16 = case.request.parameters, twin.request.parameters
        assert mxfp8["out_group32"] is True and "out_group32" not in bf16
        assert "validation" not in mxfp8 and bf16["validation"] == {"runs": 1}
        assert {k: v for k, v in mxfp8.items() if k != "out_group32"} == {
            k: v for k, v in bf16.items() if k != "validation"
        }
        assert mxfp8["qo_rope"] == "op" and mxfp8["kv_dtype"] == "fp8"
        pairs += 1
    assert pairs == windows
    registry = _suite_registry()
    for case in suite.cases:
        if case.request.registration is not None:
            assert registry.get_by_name(case.request.registration), case.id

    _stop_at_selection(monkeypatch, include_moe_and_residual=False)
    for case in suite.cases:
        _check_generator_parameters(case)


@pytest.mark.parametrize("coverage_only", [False, True])
def test_dep8_decode_chain_suite(tmp_path, coverage_only):
    import json
    from collections import defaultdict

    config = tmp_path / "config.json"
    ratios = [0] * 2 + [2] * 18 + [1] * 20
    config.write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 40,
                    "compress_ratios": ratios + [0] * 3,
                }
            }
        )
    )
    args = ["--decode-chain", str(config), "--out", str(tmp_path)]
    maker = _maker()
    if coverage_only:
        with pytest.raises(SystemExit):
            maker.main(["--decode-coverage", "--out", str(tmp_path)])
        args.append("--decode-coverage")
    assert maker.main(args) == 0
    assert maker.main([*args, "--check"]) == 0
    with pytest.raises(SystemExit):
        maker.main([*args, "--no-validation"])
    suite = load_suite(tmp_path / "gfx950-dsv41-dep8-final-wo-a-chain.json")
    assert (
        suite.timer.replay_warmup_iterations == suite.timer.eager_warmup_iterations == 5
    )
    _load_builtin_generators()
    coverage = defaultdict(set)
    seeds = {}
    for case in suite.cases:
        req = case.request
        assert (req.family, req.mode) in _BENCHMARK_GENERATORS
        assert case.measurement_blocks == 30
        p = req.parameters
        eager = coverage_only and p["batch"] == p["graph_batch"]
        assert req.timing_mode == ("eager" if eager else "graph_replay")
        assert ("/eager-" in case.id) == eager
        assert p["validation"] == {"runs": 1}
        assert p["query_rope"] == "prologue" and p["output_rope"] and p["mxfp8_out"]
        assert p["local_heads"] == 64 and p["cache_format"] == "e4m3"
        assert p["q_len_per_req"] == 6 and p["context_lengths"] == maker.contexts(
            p["batch"]
        )
        assert p["compress_ratio"] == ratios[p["layer"]]
        key = (p["graph_batch"] * 6, p["batch"], p["weights"])
        coverage[key + (req.cold_cache,)].add(p["layer"])
        assert seeds.setdefault(key + (p["layer"],), req.seed) == req.seed
    if coverage_only:
        batches = {426: (24, 45, 47, 70, 71), 468: (25, 52, 54, 71, 77, 78)}
        assert coverage == {
            (rows, batch, "checkpoint", cold): set(range(40))
            for rows, live in batches.items()
            for batch in live
            for cold in (False, True)
        }
        assert len(suite.cases) == len(coverage) * 40
        return
    extents = {150, 420, *range(426, 511, 6), 516, 594, 636}
    assert len(suite.cases) == len(extents) * 2 * 2 * (40 + 3)
    for rows in extents:
        partial = 46 if rows == 426 else min(53, rows // 6 - 1)
        for live in (rows // 6, partial):
            for cold in (False, True):
                assert coverage[rows, live, "checkpoint", cold] == set(range(40))
                assert coverage[rows, live, "generated", cold] == {0, 2, 20}


def test_prompt_store_suite(tmp_path):
    import json
    from collections import defaultdict

    maker = _maker()
    config = tmp_path / "config.json"
    ratios = [0] * 2 + [2] * 18 + [1] * 20
    config.write_text(
        json.dumps(
            {"text_config": {"num_hidden_layers": 40, "compress_ratios": ratios}}
        )
    )
    args = ["--prompt-chain", str(config), "--out", str(tmp_path)]
    assert maker.main(args) == 0
    assert maker.main([*args, "--check"]) == 0
    with pytest.raises(SystemExit):
        maker.main([*args, "--no-validation"])
    suite = load_suite(tmp_path / "gfx950-dsv41-dep8-prompt-chain.json")
    _load_builtin_generators()
    seen = defaultdict(set)
    seeds = {}
    for case in suite.cases:
        req = case.request
        assert (req.family, req.mode) in _BENCHMARK_GENERATORS
        p = req.parameters
        assert req.timing_mode == "eager" and p["validation"] == {"runs": 1}
        rows = sum(int(pair.split(":")[1]) for pair in p["requests"].split(","))
        key = (p["projection"], rows, p["layer"])
        assert seeds.setdefault(key, req.seed) == req.seed
        assert p["compress_ratio"] == ratios[p["layer"]]
        seen[key].add((req.cold_cache, p["endpoint"]))
    assert seen == {
        (site, m, l): {
            (cold, end) for cold in (False, True) for end in ("producer", "consumer")
        }
        for site in ("wq_b", "wo_b", "wq_a_wkv")
        for m in (32400, 32767, 32768)
        for l in (0, 2, 20)
    }


def test_prompt_store_checkpoint():
    import json
    import os

    import torch
    from tokenspeed_kernel.benchmark.generators import _gluon_dsv41_chain as chain
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_prompt import _weights

    if "TOKENSPEED_DSV41_CHECKPOINT" not in os.environ:
        pytest.skip("needs the local DSV4.1 Flash checkpoint")
    root = Path(os.environ["TOKENSPEED_DSV41_CHECKPOINT"])
    raw = json.loads((root / "config.json").read_text())
    with torch.no_grad():
        for ratio in (0, 1, 2):
            layer = raw["text_config"]["compress_ratios"].index(ratio)
            _, attn = chain._attention_layer(raw, layer, "cpu")
            for site, n, k in (
                ("wq_a_wkv", 1792, 5120),
                ("wq_b", 32768, 1280),
                ("wo_b", 5120, 8192),
            ):
                b, s, extra = _weights(root, attn, site)
                linear = getattr(attn, site)
                assert b.shape == (n, k) and s.shape == (n // 32, k // 32)
                assert torch.equal(linear.weight.view(torch.uint8), b.view(torch.uint8))
                assert torch.equal(linear.weight_scale_inv, s.repeat_interleave(32, 0))
                assert extra
            assert attn._q_scale_layout(None, False) == "canonical"


def test_prompt_store_guard(monkeypatch):
    import torch
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_prompt import (
        _check_launches,
        _rmsnorm_fp8_group32_ue8m0,
        _swa_rope_insert,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import dep8_regions, mm

    monkeypatch.setattr(dep8_regions, "NT_STORE_FORCED", True)
    assert not mm._nt_store_launch_option(468, 5120, 8192, 3, False)
    assert not mm._nt_store_launch_option(32768, 5120, 8192, 1, True)
    x = torch.zeros(2, 1792)
    q, kv = x.split((1280, 512), 1)
    launch = {
        "SPLITS": 1,
        "SHUFFLED_B_SCALES": True,
        "FP32_SCALES": False,
        "CHANNEL_SCALES": False,
        "c_ptr": x,
        **mm._nt_store_launch_option(32767, 1792, 5120, 1, False),
    }
    calls = [
        (mm.gluon_mm_mxfp8_gfx950, launch),
        (_rmsnorm_fp8_group32_ue8m0, {"X": q}),
        (_swa_rope_insert, {"X": kv}),
    ]
    outputs = x, q, q, kv
    _check_launches("wq_a_wkv", calls, outputs, True)
    with pytest.raises(AssertionError):
        _check_launches("wq_a_wkv", calls, outputs, False)
    calls[-1][1]["X"] = kv.clone()
    with pytest.raises(AssertionError):
        _check_launches("wq_a_wkv", calls, outputs, True)


@pytest.mark.parametrize("mode", ["dsv41_prompt_chain", "dsv41_wo_b_chain"])
def test_experiment_requires_validation(mode):
    from tokenspeed_kernel.benchmark.harness import (
        BenchmarkRequest,
        BenchmarkStatus,
        KernelBenchmarkHarness,
    )
    from tokenspeed_kernel.platform import current_platform

    harness = KernelBenchmarkHarness(None, platform_provider=current_platform)
    result = harness.run(
        BenchmarkRequest(
            family="gemm",
            mode=mode,
            parameters={},
            solution=None,
            registration=None,
            cold_cache=False,
            seed=1,
        ),
        measurement_blocks=1,
        validate=False,
    )
    assert result.status == BenchmarkStatus.INVALID_CASE
    assert result.error_message == "EXPERIMENT requires paired validation"


def test_dep8_wo_b_suite(tmp_path):
    import json
    from collections import defaultdict

    config = tmp_path / "config.json"
    ratios = [0] * 2 + [2] * 18 + [1] * 20
    config.write_text(
        json.dumps(
            {"text_config": {"num_hidden_layers": 40, "compress_ratios": ratios}}
        )
    )
    args = ["--decode-chain", str(config), "--wo-b", "--out", str(tmp_path)]
    maker = _maker()
    assert maker.main(args) == 0
    assert maker.main([*args, "--check"]) == 0
    for incompatible in ("--no-validation", "--decode-coverage"):
        with pytest.raises(SystemExit):
            maker.main([*args, incompatible])
    _load_builtin_generators()
    suite = load_suite(tmp_path / "gfx950-dsv41-dep8-decode-chain.json")
    coverage = defaultdict(set)
    seeds = {}
    for case in suite.cases:
        req = case.request
        assert (
            req.mode == "dsv41_wo_b_chain"
            and (req.family, req.mode) in _BENCHMARK_GENERATORS
        )
        p = req.parameters
        assert p["weights"] == "checkpoint" and p["validation"] == {"runs": 1}
        assert p["q_len_per_req"] == 6 and p["compress_ratio"] == ratios[p["layer"]]
        assert p["context_lengths"] == maker.contexts(p["batch"])
        key = (p["graph_batch"], p["batch"], p["layer"])
        assert seeds.setdefault(key, req.seed) == req.seed
        coverage[key[:2] + (req.timing_mode, req.cold_cache)].add(p["layer"])
    expected = {}
    for graph in range(70, 87):
        live = {graph, 46 if graph == 71 else 53}
        live.update({71: (24, 45, 47, 70), 78: (25, 52, 54, 71, 77)}.get(graph, ()))
        for cold in (False, True):
            expected[graph, graph, "eager", cold] = set(range(40))
            for batch in live:
                expected[graph, batch, "graph_replay", cold] = set(range(40))
    assert coverage == expected
    assert len(suite.cases) == len(expected) * 40


def test_wo_b96_first_difference():
    import torch
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import _check_bytes

    # At the BF16 midpoint, adding a half FP32 ulp twice separately loses
    # both terms. Starting a fresh partial at 2560 keeps both.
    # Four layer-32 wo_b coefficients (output 0) with constructed inputs.
    indices = [3, 148, 2582, 2833]
    x = torch.zeros(1, 8192)
    x[0, indices] = torch.tensor([-256, -256, 256, -256]).float()
    sa = torch.full((1, 256), 127, dtype=torch.uint8)
    sa[0, [0, 4, 80, 88]] = torch.tensor([124, 117, 100, 100], dtype=torch.uint8)
    b = torch.zeros(2, 8192)
    b[1, indices] = torch.tensor([-128, -64, 128, -128]).float()
    b = b.to(torch.float8_e4m3fn)
    sb = torch.full_like(sa, 115)
    control = [x, sa, x.to(b.dtype), sa, torch.tensor([[0, 1 + 2**-7]]).bfloat16()]
    trial = [*control[:4], torch.tensor([[0, 1]]).bfloat16()]
    with pytest.raises(AssertionError, match="at B: flat_row=0 col=1 byte=0") as exc:
        _check_bytes(trial, control, b_weights=(b, sb))
    message = str(exc.value)
    assert "got=1.0 (0x80) expected=1.0078125 (0x81)" in message
    assert "model_split64=1.0039063692092896 -> 1.0078125" in message
    assert "model_serial128=1.00390625 -> 1.0" in message


@pytest.mark.parametrize("layer", [22, 31, 32])
def test_wo_b96_checkpoint_layout(layer):
    import os

    import torch
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import (
        _check_b_layout,
        _checkpoint,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, mm

    if "TOKENSPEED_DSV41_CHECKPOINT" not in os.environ:
        pytest.skip("needs the local DSV4.1 Flash checkpoint")
    root = Path(os.environ["TOKENSPEED_DSV41_CHECKPOINT"])
    weights = _checkpoint(root, layer, ("attn.wo_b.weight", "attn.wo_b.scale"))
    b = weights["attn.wo_b.weight"]
    bs = weights["attn.wo_b.scale"].view(torch.uint8)
    expanded = bs.repeat_interleave(32, 0)
    packed = decode.preshuffle_mxfp8_decode_weight(b)
    shuffled = mm.shuffle_mxfp8_weight_scales(expanded)
    _check_b_layout(b, bs, b, expanded, packed, shuffled)
    shuffled[0, 0] ^= 1
    with pytest.raises(AssertionError, match="shuffled B scales"):
        _check_b_layout(b, bs, b, expanded, packed, shuffled)


def test_projection_observer():
    from tokenspeed_kernel.benchmark.generators._gluon_dsv41_chain import (
        _projection_observer,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, mm

    large = mm.gluon_mm_mxfp8_gfx950
    small = decode.gluon_mm_mxfp8_decode_gfx950
    reduce = mm.gluon_mm_mxfp8_reduce_gfx950
    observed = {}
    observe = _projection_observer(observed, arm=True, wo_b96=False, nt_store=False)

    def split():
        small.pre_run_hooks[-1](GROUP_N=1024, SCALE_CHUNK=1)
        large.pre_run_hooks[-1](
            M=420, N=5120, BLOCK_M=128, BLOCK_N=256, BLOCK_K=128, SPLITS=3
        )

    with pytest.raises(AssertionError, match="wrong measured projection"):
        with observe("eager_warmup"):
            split()
    assert not observed
    with observe("graph_capture"):
        split()
        reduce.pre_run_hooks[-1]()
    assert observed == dict(
        kernel="gluon_mm_mxfp8_gfx950",
        phase="graph_capture",
        rows=420,
        output_bytes=420 * 5120 * 2,
        tile=[128, 256, 128],
        scale_chunks=[1],
        splits=3,
        reduced=True,
        arm=True,
        wo_b96=False,
        nt_store=False,
    )
    observe = _projection_observer(observed, arm=True, wo_b96=False, nt_store=True)
    with observe("eager_warmup"):
        large.pre_run_hooks[-1](
            M=32768,
            N=32768,
            BLOCK_M=256,
            BLOCK_N=256,
            BLOCK_K=128,
            SPLITS=1,
            NT_STORE_ALLOWED=True,
        )
    assert observed["nt_store"] and not observed["reduced"]
    observe = _projection_observer(observed, arm=True, wo_b96=True, nt_store=False)
    with observe("graph_capture"):
        small.pre_run_hooks[-1](GROUP_N=1024, SCALE_CHUNK=4)
        small.pre_run_hooks[-1](
            M=468,
            N=5120,
            BLOCK_M=96,
            BLOCK_N=128,
            BLOCK_K=128,
            SPLIT_K=1,
            B_PRESHUFFLED=True,
        )
    assert observed["wo_b96"] and observed["scale_chunks"] == [4]
