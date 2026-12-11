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

"""TOKENSPEED_DSV41_INDEX_ROUTE=auto.

Without a GPU: the switch is off by default, the forcing switch takes
precedence, and the route's decisions over the shapes of the decode route
grid (gfx950-dsv41-dep8-indexer-route.json) equal the table below, which the
grid's measurements gave (r2-idx-route).

On a gfx950 GPU, at the crossover shapes (each side of every corner of the
table), the routed call's outputs equal the one-level path's bit for bit (the
exact top-512 sets, ascending and -1 padded, their counts and the source's
candidate blocks).
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

_ENVS = (
    "TOKENSPEED_DSV41_INDEX_ROUTE",
    "TOKENSPEED_DSV41_INDEX_TWO_LEVEL",
    "TOKENSPEED_DSV41_PREFILL_TWO_LEVEL",
    "TOKENSPEED_DSV41_PREFILL_SCORER",
    "TOKENSPEED_DSV41_TOKEN_SELECT",
)
_NEXT_N = 6
# Decode tables at the served max-model-len (1M tokens): 8,192 pages at ratio
# 2, 16,384 at ratio 1.
_PAGES = {"dense": 8192, "source": 16384, "consumer": 16384}
_BATCHES = range(1, 161)


def _ir():
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    return indexer_route


def _gi():
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    return gi


@pytest.fixture
def clean_env(monkeypatch):
    for var in _ENVS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def _route(table, kind, topk=512):
    gi = _gi()
    rows = table.shape[0]
    cand = (
        torch.zeros((rows, 2048), dtype=torch.int32) if kind == "consumer" else None
    )
    return gi._two_level_route(
        table,
        torch.empty((2, 64, 68), dtype=torch.uint8),
        cand,
        topk,
        None,
        gi.launch_gfx950_logits,
        2048 if kind == "source" else 0,
    )


# ----------------------------------------------------------------- route (no GPU)


def test_switches_default_off(clean_env):
    ir = _ir()
    assert not ir.index_route_auto()
    for kind in _PAGES:
        for bs in (1, 22, 90, 160):
            table = torch.zeros((bs * _NEXT_N, _PAGES[kind]), dtype=torch.int32)
            assert not _route(table, kind)
    clean_env.setenv("TOKENSPEED_DSV41_INDEX_ROUTE", "on")
    with pytest.raises(ValueError):
        _ir().index_route_auto()


# Decode batch sizes (requests of 6 rows) each kind takes the two-level path
# at under TOKENSPEED_DSV41_INDEX_ROUTE=auto, measured at the served tables:
# dense never (1.43-1.66x at 2-160 requests and contexts to 16k; 1.05x at one
# request of 1M tokens), the source at one request and from 22 (132 rows, more
# than one one-level tile of 128 rows), consumers from 12 (72 rows).
_DECODE_TWO_LEVEL = {
    "dense": set(),
    "source": {1} | set(range(22, 161)),
    "consumer": set(range(12, 161)),
}


def test_decode_route_table(clean_env):
    ir = _ir()
    gi = _gi()
    clean_env.setenv("TOKENSPEED_DSV41_INDEX_ROUTE", "auto")
    for kind, pages in _PAGES.items():
        got = set()
        for bs in _BATCHES:
            rows = bs * _NEXT_N
            table = torch.zeros((rows, pages), dtype=torch.int32)
            routed = _route(table, kind)
            keys = pages * 64
            assert routed == ir.decode_two_level(
                kind, rows, keys, gi.tiled_index_logit_rows(keys)
            ), (kind, bs)
            if routed:
                got.add(bs)
        assert got == _DECODE_TWO_LEVEL[kind], kind
    # a 64K-token table (1,026 pages at ratio 1): one one-level tile holds
    # every decode size; one request still takes the two-level path there
    for bs in _BATCHES:
        table = torch.zeros((bs * _NEXT_N, 1026), dtype=torch.int32)
        assert _route(table, "source") == (bs == 1)
    # tables of at most 65,536 keys: the one-level select does not split
    assert not _route(torch.zeros((6, 1024), dtype=torch.int32), "source")
    # one prefill row (a 1-row window's table is not broadcast)
    assert _route(torch.zeros((1, 2048), dtype=torch.int32), "source")
    assert not _route(torch.zeros((1, 2048), dtype=torch.int32), "dense")


def test_forcing_switches_take_precedence(clean_env):
    clean_env.setenv("TOKENSPEED_DSV41_INDEX_ROUTE", "auto")
    table = torch.zeros((60, 8192), dtype=torch.int32)
    assert not _route(table, "dense")
    clean_env.setenv("TOKENSPEED_DSV41_INDEX_TWO_LEVEL", "1")
    assert _route(table, "dense")
    # the decode route leaves prefill windows (a broadcast table row) alone
    clean_env.delenv("TOKENSPEED_DSV41_INDEX_TWO_LEVEL")
    shared = torch.zeros((1, 16384), dtype=torch.int32).expand(8192, -1)
    assert not _route(shared, "source")


# ----------------------------------------------------------------- GPU checks


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx950" not in arch:
        pytest.skip("gfx950 only")


def _spy(monkeypatch):
    gi = _gi()
    calls = []
    real = gi.run_dsv41_csa2_index_topk_two_level

    def counted(*args, **kwargs):
        calls.append(args[3].shape)
        return real(*args, **kwargs)

    monkeypatch.setattr(gi, "run_dsv41_csa2_index_topk_two_level", counted)
    return calls


_KINDS = {
    # kind: (ratio, candidate_topk, selection)
    "dense": (2, 0, "full"),
    "source": (1, 2048, "full_candidates"),
    "consumer": (1, 0, "reindex"),
}


def _inputs(kind, contexts, q_len, table_pages, seed, shared=False):
    from tokenspeed_kernel.benchmark.generators import dsv41 as gen

    ratio, cands, selection = _KINDS[kind]
    config = gen._DSV41Config("dsv41_flash_tp4", 64, 128, 512, 32, 8, 2048)
    x = gen.index_topk_inputs(
        config, contexts, q_len, ratio, selection, table_pages, seed,
        shared_table=shared,
    )
    x["candidate_topk"] = cands
    return x


def _run(x, env, monkeypatch):
    gi = _gi()
    for var in _ENVS:
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    rows = x["page_table"].shape[0]
    cands = x["candidate_topk"]
    out = (
        torch.full((rows, 512), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows, cands), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
    )
    gi.run_dsv41_csa2_index_topk(
        x["index_q"], x["weights"], x["index_cache"], x["page_table"],
        x["visible"], x["candidate_blocks"], 512, cands, 8, min(8192, rows), 256,
        None, out, None,
        launch_logits=gi.launch_gfx950_logits,
        select_rows=gi.select_rows_gfx950,
        select_blocks=gi.select_blocks_gfx950,
        legacy_tiles=False,
    )
    return [t.clone() for t in out]


def _assert_equal(name, got, want):
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        if not torch.equal(a, b):
            bad = (a != b).reshape(a.shape[0], -1).any(1).nonzero().flatten().tolist()
            raise AssertionError(f"{name}: output {i} differs in rows {bad[:16]} ({len(bad)})")


# (kind, batch): each side of the decode crossovers
_DECODE_POINTS = [
    ("dense", 1), ("dense", 2),
    ("source", 1), ("source", 2), ("source", 21), ("source", 22),
    ("consumer", 11), ("consumer", 12),
]


@pytest.mark.parametrize("kind,bs", _DECODE_POINTS)
@torch.inference_mode()
def test_decode_crossovers_match_one_level(kind, bs, monkeypatch):
    """Under auto, the routed call equals the one-level path bit for bit at
    contexts from 1k to 1M tokens (short and long rows in one batch)."""
    _gpu()
    calls = _spy(monkeypatch)
    g = torch.Generator().manual_seed(9100 + bs)
    contexts = [262144, 1024, 1048576 - 64, 4096, 16384, 65536]
    contexts = [contexts[i % 6] for i in range(bs)]
    if bs > 6:
        contexts = [int(c) for c in torch.randint(1024, 400_000, (bs,), generator=g)]
        contexts[::5] = [1024] * len(contexts[::5])
    x = _inputs(kind, contexts, _NEXT_N, _PAGES[kind], 9200 + bs)
    before = len(calls)
    auto = _run(x, {"TOKENSPEED_DSV41_INDEX_ROUTE": "auto"}, monkeypatch)
    routed = len(calls) - before
    one = _run(x, {}, monkeypatch)
    assert routed == int(bs in _DECODE_TWO_LEVEL[kind]), (kind, bs)
    _assert_equal(f"{kind} bs {bs}", auto, one)
    print(f"{kind} bs {bs}: routed={routed}, lengths {int(one[1].min())}..{int(one[1].max())}, equal")
