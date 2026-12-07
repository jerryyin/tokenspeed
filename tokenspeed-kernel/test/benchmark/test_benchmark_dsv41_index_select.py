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

"""The DSV4.1 indexer bench's per-request contexts and balanced-select twin.

Device-free: the context profiles (a decode batch whose requests' contexts
differ, as a DEP8 rank's do) and the ``index_select`` wrapper that holds the
gfx950 balanced selection switch while a case launches.
"""

from __future__ import annotations

import pytest
import tokenspeed_kernel.benchmark.generators.dsv41 as dsv41_generator
from tokenspeed_kernel.benchmark.harness import BenchmarkCaseError


def test_uniform_profile_keeps_every_request_at_the_context() -> None:
    assert dsv41_generator.request_contexts(5, 6, 196608, "uniform") == [196608] * 5


def test_spread16_profile_cycles_shares_of_the_longest_context() -> None:
    contexts = dsv41_generator.request_contexts(95, 6, 655360, "spread16")
    assert len(contexts) == 95
    assert max(contexts) == 655360
    assert contexts[:3] == [655360, int(655360 * 0.45), int(655360 * 0.35)]
    assert contexts[16] == 655360 and contexts[15] == int(655360 * 0.04)
    shares = dsv41_generator._CONTEXT_PROFILES["spread16"]
    mean = sum(shares) / len(shares)
    # The longest request's context is 4.1x the mean, 160k at 640k.
    assert 0.24 < mean < 0.25
    assert 159_000 < 655360 * mean < 161_000


def test_profiles_keep_the_query_rows_and_reject_unknown_names() -> None:
    assert dsv41_generator.request_contexts(17, 6, 64, "spread16")[15] == 6
    with pytest.raises(BenchmarkCaseError):
        dsv41_generator.request_contexts(2, 6, 4096, "lognormal")


def test_index_select_default_is_the_unwrapped_call() -> None:
    invoke = lambda: "out"  # noqa: E731
    assert (
        dsv41_generator._with_index_select(
            "gluon_dsv41_index_topk_gfx950", "default", invoke
        )
        is invoke
    )
    with pytest.raises(BenchmarkCaseError):
        dsv41_generator._with_index_select(
            "triton_dsv41_index_topk", "balanced", invoke
        )
    with pytest.raises(BenchmarkCaseError):
        dsv41_generator._with_index_select(
            "gluon_dsv41_index_topk_gfx950", "fast", invoke
        )


def test_index_select_balanced_holds_the_switch_while_invoking() -> None:
    indexer = pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer"
    )
    before = indexer.balanced_select_enabled_gfx950()
    seen = []
    invoke = dsv41_generator._with_index_select(
        "gluon_dsv41_index_topk_gfx950",
        "balanced",
        lambda: seen.append(indexer.balanced_select_enabled_gfx950()) or "out",
    )
    assert invoke() == "out"
    assert seen == [True]
    assert indexer.balanced_select_enabled_gfx950() is before


def test_index_score_wraps_only_a_gfx950_balanced_choice() -> None:
    invoke = lambda: "out"  # noqa: E731
    name = "gluon_dsv41_index_topk_gfx950"
    assert dsv41_generator._with_index_score(name, "default", invoke) is invoke
    with pytest.raises(BenchmarkCaseError):
        dsv41_generator._with_index_score("triton_dsv41_index_topk", "balanced", invoke)
    with pytest.raises(BenchmarkCaseError):
        dsv41_generator._with_index_score(name, "fast", invoke)


@pytest.mark.parametrize(
    ("choice", "ctas"), [("balanced", 32768), ("balanced-64k", 65536)]
)
def test_index_score_holds_the_budget_while_invoking(choice, ctas) -> None:
    indexer = pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer"
    )
    before = indexer.balanced_score_ctas_gfx950()
    seen = []
    invoke = dsv41_generator._with_index_score(
        "gluon_dsv41_index_topk_gfx950",
        choice,
        lambda: seen.append(indexer.balanced_score_ctas_gfx950()) or "out",
    )
    assert invoke() == "out"
    assert seen == [ctas]
    assert indexer.balanced_score_ctas_gfx950() == before


_TWINS = {
    "-balanced": {"index_select": "balanced"},
    "-balanced-score": {"index_score": "balanced"},
    "-balanced-both": {"index_select": "balanced", "index_score": "balanced"},
    "-balanced-score-64k": {"index_score": "balanced-64k"},
}


def test_mix_index_suite_pairs_each_case_with_its_balanced_twins() -> None:
    from pathlib import Path

    from tokenspeed_kernel.benchmark.ci import load_suite

    suite = load_suite(
        Path(__file__).parents[2]
        / "benchmarks"
        / "amd"
        / "gfx950-dsv41-dep8-mix-index.json"
    )
    cases = {case.id: case.request for case in suite.cases}
    assert len(cases) == 26
    defaults = [name for name in cases if not any(name.endswith(t) for t in _TWINS)]
    assert len(defaults) == 6
    twins = 0
    for name in defaults:
        default = dict(cases[name].parameters)
        assert default.get("index_select", "default") == "default"
        assert default.get("index_score", "default") == "default"
        for suffix, pins in _TWINS.items():
            twin = cases.get(name + suffix)
            if twin is None:
                assert suffix == "-balanced-score-64k"
                continue
            twins += 1
            params = dict(twin.parameters)
            for key, value in pins.items():
                assert params.pop(key) == value
            assert params == default
            assert twin.seed == cases[name].seed
        if "-spread" in name:
            assert default["context_profile"] == "spread16"
    assert twins == 20
