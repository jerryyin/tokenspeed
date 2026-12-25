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

"""The decode and prefill indexer's port (TOKENSPEED_DSV41_DECODE_INDEX=1 and
TOKENSPEED_DSV41_PREFILL_INDEX=1: ``indexer_route.DECODE_FORCED`` and
``PREFILL_FORCED``).

Without a GPU: the routes are off when unset outside a server's scope
(a V4.1 server's index calls run inside ``dsv41.index_route_defaults``, where
the region tables decide), the forcing switches take precedence, and
the routes' decisions over the shapes of the route grids
(gfx950-dsv41-dep8-indexer-route.json,
gfx950-dsv41-dep8-prefill-indexer-route.json) equal the tables below, which
the grids' measurements gave.

On a gfx950 GPU, at the crossover shapes (each side of every corner of the
tables), the routed call's outputs equal the one-level path's: decode calls bit for
bit (the exact top-512 sets, ascending and -1 padded, their counts and the
source's candidate blocks); prefill windows have the qtile path's top-512
sets, counts and candidate blocks, keys tied with a row's 512th logit within
2**-17 of their magnitude allowed and counted (the two-level selection and
prefill32 round their sums differently from qtile).
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

_ENVS = (
    "TOKENSPEED_DSV41_INDEX_TWO_LEVEL",
    "TOKENSPEED_DSV41_TWO_LEVEL_SHORT",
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
    # the forcing switches are read once, at import: unset here
    monkeypatch.setattr(_ir(), "PREFILL_FORCED", None)
    monkeypatch.setattr(_ir(), "DECODE_FORCED", None)
    return monkeypatch


def _dep8_scope():
    """A gfx950 DEP8 server's scope (attention TP 1 at 64 heads, KV
    parallelism 1; ratio-2 dense layers, the ratio-1 source and consumers)."""
    from tokenspeed_kernel.regions import RegionKey

    ir = _ir()
    return ir.server_scope(
        RegionKey("gfx950", "deepseek_v41", "kvp1", heads=64, context=1048576),
        ((ir.DENSE, 2), (ir.SOURCE, 1), (ir.CONSUMER, 1)),
    )


def _route(table, kind, topk=512):
    gi = _gi()
    rows = table.shape[0]
    cand = torch.zeros((rows, 2048), dtype=torch.int32) if kind == "consumer" else None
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
    assert ir.current_scope() is None
    assert not ir.decode_port(ir.CONSUMER, 540, 1048576)
    assert not ir.prefill_port(ir.DENSE, 8192, 66688)
    for kind in _PAGES:
        for bs in (1, 22, 90, 160):
            table = torch.zeros((bs * _NEXT_N, _PAGES[kind]), dtype=torch.int32)
            assert not _route(table, kind)
        shared = torch.zeros((1, 16384), dtype=torch.int32).expand(8192, -1)
        assert not _route(shared, kind)
    for table in (ir.DECODE_INDEX_REGIONS, ir.PREFILL_INDEX_REGIONS):
        with pytest.raises(ValueError):
            table.forced({table.switch: "auto"})


def test_unset_switches_follow_the_servers_scope(clean_env):
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.regions import RegionKey

    ir = _ir()
    decode = torch.zeros((90 * _NEXT_N, _PAGES["consumer"]), dtype=torch.int32)
    # an 8,192-row dense window after 133,376 cached tokens (the region's)
    window = torch.zeros((1, 1106), dtype=torch.int32).expand(8192, -1)
    # a 4,096-row one (outside it: main's path unless forced)
    short = torch.zeros((1, 1074), dtype=torch.int32).expand(4096, -1)
    assert ir.prefill_two_level(ir.DENSE, 4096, 1074 * 64)
    assert not _route(decode, "consumer") and not _route(window, "dense")
    key = RegionKey("gfx950", "deepseek_v41", "kvp1", heads=64, context=1048576)
    ratios = ((ir.DENSE, 2), (ir.SOURCE, 1), (ir.CONSUMER, 1))
    # 100 requests: 600 rows, past the decode table's 570
    many = torch.zeros((100 * _NEXT_N, _PAGES["consumer"]), dtype=torch.int32)
    with dsv41.index_route_defaults(key, ratios):
        assert ir.current_scope() == ir.IndexScope(key, ratios)
        assert _route(window, "dense") and not _route(short, "dense")
        assert _route(decode, "consumer") and not _route(many, "consumer")
        clean_env.setattr(ir, "PREFILL_FORCED", False)
        clean_env.setattr(ir, "DECODE_FORCED", False)
        assert not _route(window, "dense") and not _route(decode, "consumer")
        clean_env.setattr(ir, "PREFILL_FORCED", True)
        clean_env.setattr(ir, "DECODE_FORCED", True)
        assert _route(window, "dense") and _route(short, "dense")
        assert _route(decode, "consumer") and _route(many, "consumer")
        clean_env.setattr(ir, "PREFILL_FORCED", None)
        clean_env.setattr(ir, "DECODE_FORCED", None)
    # decode tables of another width (a 65,536-token --max-model-len)
    with dsv41.index_route_defaults(replace(key, context=65600), ratios):
        assert not _route(decode, "consumer")
    with dsv41.index_route_defaults(None):
        assert ir.current_scope() is None
    with dsv41.index_route_defaults(replace(key, layout="kvp2"), ratios):
        assert not _route(window, "dense") and not _route(decode, "consumer")
    with dsv41.index_route_defaults(replace(key, heads=32), ratios):
        assert not _route(window, "dense") and not _route(decode, "consumer")
    # the scope holds only inside the block
    assert ir.current_scope() is None
    assert not _route(decode, "consumer") and not _route(window, "dense")
    clean_env.setattr(ir, "DECODE_FORCED", True)
    assert _route(decode, "consumer")


# Decode batch sizes (requests of 6 rows) each kind takes the two-level path
# at where the port runs (its kind floors), measured at the served tables:
# dense from 74 requests (444 rows, DENSE_MIN_ROWS) with the two-level path's
# short rows (the default, TOKENSPEED_DSV41_TWO_LEVEL_SHORT=16384; main's
# one-level path won at 46 requests, the port at 74 and 86), never without
# them (1.43-1.66x at 2-160 requests and contexts to 16k; 1.05x at one
# request of 1M tokens); the source at one request and from 22 (132 rows,
# more than one one-level tile of 128 rows), consumers from 12 (72 rows).
_DECODE_TWO_LEVEL = {
    "dense": set(range(74, 161)),
    "source": {1} | set(range(22, 161)),
    "consumer": set(range(12, 161)),
}


@pytest.mark.parametrize("source", ["forced", "table"])
@pytest.mark.parametrize("short", ["", "16384", "8192", "0"])
def test_decode_route_table(clean_env, short, source):
    """Forced, the kind floors decide at every batch; with nothing set in a
    DEP8 server's scope, only at the decode table's 276-570 rows (46-95
    requests), main's path elsewhere."""
    import contextlib

    ir = _ir()
    gi = _gi()
    scope = contextlib.nullcontext()
    if source == "forced":
        clean_env.setattr(ir, "DECODE_FORCED", True)
    else:
        scope = _dep8_scope()
    clean_env.setenv("TOKENSPEED_DSV41_TWO_LEVEL_SHORT", short)
    expected = dict(_DECODE_TWO_LEVEL)
    if short not in ("", "16384"):
        expected["dense"] = set()
    if source == "table":
        expected = {k: v & set(range(46, 96)) for k, v in expected.items()}
    with scope:
        for kind, pages in _PAGES.items():
            got = set()
            for bs in _BATCHES:
                rows = bs * _NEXT_N
                table = torch.zeros((rows, pages), dtype=torch.int32)
                routed = _route(table, kind)
                keys = pages * 64
                assert routed == (
                    ir.decode_port(kind, rows, keys)
                    and ir.decode_two_level(
                        kind, rows, keys, gi.tiled_index_logit_rows(keys)
                    )
                ), (kind, bs)
                if routed:
                    got.add(bs)
            assert got == expected[kind], kind
    if source == "table":
        return
    # a 64K-token table (1,026 pages at ratio 1): one one-level tile holds
    # every decode size; one request still takes the two-level path there
    for bs in _BATCHES:
        table = torch.zeros((bs * _NEXT_N, 1026), dtype=torch.int32)
        assert _route(table, "source") == (bs == 1)
    # tables of at most 65,536 keys: the one-level select does not split
    assert not _route(torch.zeros((6, 1024), dtype=torch.int32), "source")
    # a one-row prefill window (its table row is not broadcast) at 65k-1M
    # keys: the fused select's one workgroup loses to the split select
    for pages in (1025, 2048, 16384):
        for rows in range(1, 6):
            assert not _route(torch.zeros((rows, pages), dtype=torch.int32), "source")
    assert _route(torch.zeros((6, 1025), dtype=torch.int32), "source")


def test_short_keys_switch(clean_env):
    ir = _ir()
    assert ir.two_level_short_keys() == 16384
    assert ir.two_level_short_keys(source=True) == 8192
    clean_env.setenv("TOKENSPEED_DSV41_TWO_LEVEL_SHORT", "4096")
    assert ir.two_level_short_keys() == 4096
    clean_env.setenv("TOKENSPEED_DSV41_TWO_LEVEL_SHORT", "0")
    assert ir.two_level_short_keys() == 0
    for bad in ("16388", "-4", "1001"):
        clean_env.setenv("TOKENSPEED_DSV41_TWO_LEVEL_SHORT", bad)
        with pytest.raises(ValueError):
            ir.two_level_short_keys()


def test_forcing_switches_take_precedence(clean_env):
    clean_env.setattr(_ir(), "DECODE_FORCED", True)
    clean_env.setenv("TOKENSPEED_DSV41_TWO_LEVEL_SHORT", "0")
    table = torch.zeros((60, 8192), dtype=torch.int32)
    assert not _route(table, "dense")
    clean_env.setenv("TOKENSPEED_DSV41_INDEX_TWO_LEVEL", "1")
    assert _route(table, "dense")
    # prefill windows: the port forced takes the two-level selection at its
    # corners only (a 16-row window over 4,096 keys keeps the one-level path)
    shared = torch.zeros((1, 64), dtype=torch.int32).expand(16, -1)
    clean_env.setattr(_ir(), "PREFILL_FORCED", True)
    assert not _route(shared, "dense")
    assert _route(torch.zeros((1, 2048), dtype=torch.int32).expand(16, -1), "dense")


# Prefill windows of the route grid where the port runs
# (TOKENSPEED_DSV41_PREFILL_INDEX=1 everywhere; its region with nothing set):
# t the two-level selection, p prefill32 + the radix select, o qtile + the radix
# select, - not an index_topk call (at most 512 keys, or a consumer the runtime
# scores as a full scan). Rows 2 .. 8192 (powers of two) down, starts across.
_STARTS = (
    0,
    2048,
    4096,
    8192,
    16384,
    32768,
    49152,
    65536,
    98304,
    131072,
    196608,
    262144,
    524288,
    1040384,
)
_ROWS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
_PREFILL_TABLE = {
    # ratio 2 full scan: keys = (start + rows) / 2
    ("dense", 2): """
        -ooooooooooooo
        -ooooooooooooo
        -ooooooooooott
        -oooooooooottt
        -oooooooooottt
        -oooooooottttt
        -ooooooppttttt
        -ooooppppttttt
        -ooopppppttttt
        -ppppppppttttt
        pppppppptttttt
        pppppppptttttt
        pppppppptttttt""",
    # ratio 1 candidate source: keys = start + rows
    ("source", 1): """
        -ooooooooooooo
        -ooooooooooooo
        -oooooootttttt
        -oooooootttttt
        -oooootttttttt
        -oooottttttttt
        -oooottttttttt
        -ooopttttttttt
        -ooppttttttttt
        pppppttttttttt
        pppppttttttttt
        pppppttttttttt
        pppppttttttttt""",
}


def _expected(kind, ratio):
    rows = [r.strip() for r in _PREFILL_TABLE[(kind, ratio)].strip().splitlines()]
    return {
        (r, s): row[i] for r, row in zip(_ROWS, rows) for i, s in enumerate(_STARTS)
    }


def _decide(kind, rows, start, ratio):
    ir = _ir()
    keys = -(-((start + rows) // ratio) // 64) * 64
    if keys <= 512:
        return "-"
    if ir.prefill_two_level(kind, rows, keys):
        return "t"
    return "p" if ir.prefill_scorer32(rows, keys) else "o"


def test_prefill_route_table_literal_matches_rules():
    """The literal tables above are the rules' decisions."""
    for kind, ratio in _PREFILL_TABLE:
        want = _expected(kind, ratio)
        for (rows, start), mark in want.items():
            assert _decide(kind, rows, start, ratio) == mark, (kind, rows, start)


@pytest.mark.parametrize("source", ["forced", "table"])
def test_prefill_route_through_two_level_route(clean_env, source):
    """Forced, every window of the grid takes the corners' decision; with
    nothing set in a DEP8 server's scope, only the 8,192-row windows of the
    region (24,832-597,760 cached tokens) do, the rest keep main's path."""
    ir = _ir()
    if source == "forced":
        clean_env.setattr(ir, "PREFILL_FORCED", True)
    for kind, ratio in _PREFILL_TABLE:
        for (rows, start), mark in _expected(kind, ratio).items():
            if mark == "-":
                continue
            pages = -(-((start + rows) // ratio) // 64)
            shared = torch.zeros((1, pages), dtype=torch.int32).expand(rows, -1)
            if source == "forced":
                assert _route(shared, kind) == (mark == "t"), (kind, rows, start)
                continue
            assert not _route(shared, kind), (kind, rows, start)
            inside = rows == 8192 and 24832 <= pages * 64 * ratio - rows <= 597760
            with _dep8_scope():
                assert _route(shared, kind) == (inside and mark == "t"), (
                    kind,
                    rows,
                    start,
                )
    # consumers: never (main's one-level path), whatever the rows and history
    for rows in (2, 64, 72, 128, 8192):
        for pages in (300, 2048, 9341):
            shared = torch.zeros((1, pages), dtype=torch.int32).expand(rows, -1)
            assert not _route(shared, "consumer")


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
        config,
        contexts,
        q_len,
        ratio,
        selection,
        table_pages,
        seed,
        shared_table=shared,
    )
    x["candidate_topk"] = cands
    return x


def _run(x, env, monkeypatch, prefill=False, decode=False):
    """The call with ``env`` set and the forcing switches at ``prefill`` and
    ``decode`` (``indexer_route.PREFILL_FORCED``, ``DECODE_FORCED``; False:
    main's path)."""
    gi = _gi()
    for var in _ENVS:
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setattr(_ir(), "PREFILL_FORCED", prefill)
    monkeypatch.setattr(_ir(), "DECODE_FORCED", decode)
    rows = x["page_table"].shape[0]
    cands = x["candidate_topk"]
    out = (
        torch.full((rows, 512), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows, cands), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
    )
    gi.run_dsv41_csa2_index_topk(
        x["index_q"],
        x["weights"],
        x["index_cache"],
        x["page_table"],
        x["visible"],
        x["candidate_blocks"],
        512,
        cands,
        8,
        min(8192, rows),
        256,
        None,
        out,
        None,
        launch_logits=gi.launch_gfx950_logits,
        select_rows=gi.select_rows_gfx950,
        select_blocks=gi.select_blocks_gfx950,
        legacy_tiles=False,
        rows_within_blocks=True,
        group_requests=True,
        packed_logits=True,
        split_rows=gi.split_rows_gfx950,
        block_maxima=gi.block_maxima_gfx950,
        gather_blocks=True,
    )
    return [t.clone() for t in out]


def _assert_equal(name, got, want):
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        if not torch.equal(a, b):
            bad = (a != b).reshape(a.shape[0], -1).any(1).nonzero().flatten().tolist()
            raise AssertionError(
                f"{name}: output {i} differs in rows {bad[:16]} ({len(bad)})"
            )


# (kind, batch): each side of the decode crossovers
_DECODE_POINTS = [
    ("dense", 1),
    ("dense", 2),
    ("dense", 73),
    ("dense", 74),
    ("dense", 90),
    ("source", 1),
    ("source", 2),
    ("source", 21),
    ("source", 22),
    ("consumer", 11),
    ("consumer", 12),
]


@pytest.mark.parametrize("kind,bs", _DECODE_POINTS)
@torch.inference_mode()
def test_decode_crossovers_match_one_level(kind, bs, monkeypatch):
    """With the port forced, the routed call equals the one-level path bit for bit at
    contexts from 1k to 1M tokens (short and long rows in one batch)."""
    _gpu()
    calls = _spy(monkeypatch)
    g = torch.Generator().manual_seed(9100 + bs)
    contexts = [262144, 1024, 1048576 - 64, 4096, 16384, 65536]
    contexts = [contexts[i % 6] for i in range(bs)]
    if bs > 6:
        contexts = [int(c) for c in torch.randint(1024, 400_000, (bs,), generator=g)]
        contexts[::5] = [1024] * len(contexts[::5])
    if kind == "dense" and bs > 6:
        # rows on both sides of the short rows' limits (512, 8,192 and
        # 16,384 keys at ratio 2)
        edges = [1030, 16380, 16390, 32760, 32768, 32780, 24000, 9000]
        contexts[1::3] = [edges[i % len(edges)] for i in range(len(contexts[1::3]))]
    x = _inputs(kind, contexts, _NEXT_N, _PAGES[kind], 9200 + bs)
    before = len(calls)
    auto = _run(x, {}, monkeypatch, decode=True)
    routed = len(calls) - before
    one = _run(x, {}, monkeypatch)
    assert routed == int(bs in _DECODE_TWO_LEVEL[kind]), (kind, bs)
    _assert_equal(f"{kind} bs {bs}", auto, one)
    print(
        f"{kind} bs {bs}: routed={routed}, lengths {int(one[1].min())}..{int(one[1].max())}, equal"
    )


def _prefill_logits(x, row):
    """The qtile scorer's logits of one row of a window (the one-level
    reference; a row at a time keeps the launch's int32 offsets in range)."""
    gi = _gi()
    r = slice(row, row + 1)
    values, scales, folded = gi._pack_index_q(
        x["index_q"][r], x["weights"][r], None, None
    )
    out = torch.full((1, x["page_table"].shape[1] * 64), float("-inf"), device="cuda")
    gi.launch_gfx950_logits(
        values,
        scales,
        folded,
        x["index_cache"].flatten(1),
        x["page_table"][r],
        x["visible"][r],
        None,
        out,
        256,
        None,
    )
    return out[0]


def _assert_sets(name, got, want, x):
    """Equal counts and candidate blocks; top-512 sets equal or differing only
    in keys tied with the row's 512th qtile logit within 2**-17 (counted)."""
    assert torch.equal(got[1], want[1]), f"{name}: counts differ"
    if x["candidate_topk"]:
        rows = got[2].shape[0]
        for r in range(rows):
            a = set(got[2][r, : int(got[3][r])].tolist())
            b = set(want[2][r, : int(want[3][r])].tolist())
            assert a == b, f"{name}: candidate blocks of row {r} differ"
    if torch.equal(got[0], want[0]):
        return 0
    ties = 0
    for r in (got[0] != want[0]).any(1).nonzero().flatten().tolist():
        n = int(want[1][r])
        a = set(got[0][r, :n].tolist())
        b = set(want[0][r, :n].tolist())
        if a == b:
            continue
        vis = int(x["visible"][r])
        lg = _prefill_logits(x, r)[:vis]
        kth = lg.topk(min(512, vis)).values[-1]
        diff = torch.tensor(sorted(a ^ b), device="cuda")
        gap = (lg[diff] - kth).abs().double()
        scale = lg[diff].abs().double().max() + kth.abs().double()
        assert bool(
            (gap <= 2.0**-17 * scale + 1e-30).all()
        ), f"{name}: row {r} not a boundary tie"
        ties += 1
    return ties


# (kind, rows, start, expected decision): each side of every prefill corner
_PREFILL_POINTS = [
    ("dense", 8, 524288, "t"),
    ("dense", 4, 524288, "o"),
    ("dense", 8, 262144, "o"),
    ("dense", 16, 262144, "t"),
    ("dense", 16, 196608, "o"),
    ("dense", 64, 131072, "t"),
    ("dense", 32, 131072, "o"),
    ("dense", 64, 98304, "o"),
    ("dense", 2048, 98304, "t"),
    ("dense", 2048, 65536, "p"),
    ("dense", 1024, 2048, "p"),
    ("dense", 512, 2048, "o"),
    ("dense", 512, 16384, "p"),
    ("dense", 256, 32768, "p"),
    ("dense", 256, 16384, "o"),
    ("dense", 128, 65536, "p"),
    ("dense", 128, 49152, "o"),
    ("source", 8, 98304, "t"),
    ("source", 8, 65536, "o"),
    ("source", 4, 1040384, "o"),
    ("source", 32, 49152, "t"),
    ("source", 16, 49152, "o"),
    ("source", 64, 32768, "t"),
    ("source", 64, 16384, "o"),
    ("source", 1024, 16384, "p"),
    ("source", 512, 8192, "p"),
    ("source", 256, 8192, "o"),
    ("consumer", 64, 32768, "o"),
    ("consumer", 128, 32768, "o"),
    ("consumer", 8192, 133376, "o"),
    # block maxima past the one-level peak: the two-level path's row tiles
    ("dense", 4096, 1040384, "t"),
    ("source", 8192, 262144, "t"),
]


@pytest.mark.parametrize("kind,rows,start,mark", _PREFILL_POINTS)
@torch.inference_mode()
def test_prefill_crossovers_match_one_level(kind, rows, start, mark, monkeypatch):
    """With the port forced, a window has the qtile path's top-512 sets, counts and
    candidate blocks (the two-level selection and prefill32 round their sums
    differently: keys tied with the 512th logit within the bound are allowed
    and counted)."""
    _gpu()
    calls = _spy(monkeypatch)
    ratio = _KINDS[kind][0]
    pages = -(-((start + rows) // ratio) // 64)
    x = _inputs(kind, [start + rows], rows, pages, 9300 + rows, shared=True)
    assert _decide(kind, rows, start, ratio) == mark or kind == "consumer"
    before = len(calls)
    auto = _run(x, {}, monkeypatch, prefill=True)
    routed = len(calls) - before
    one = _run(x, {}, monkeypatch)
    assert routed == int(mark == "t"), (kind, rows, start)
    ties = _assert_sets(f"{kind} r{rows} s{start}", auto, one, x)
    print(f"{kind} r{rows} s{start}: {mark}, routed={routed}, tie rows {ties}")
