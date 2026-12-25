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

"""The two-level path forced (the port, TOKENSPEED_DSV41_DECODE_INDEX=1, with
its kind floors lifted) at the shapes a server passes.

The route (``_two_level_route``) sends a call to the two-level path only when
that path serves its shape; everything else keeps the one-level path. Checked
without a GPU: the route's decision for every candidate width 1..2048, the
rows, tables, top-k, token-select and scratch bounds. On a gfx950 GPU, with
the route on against the one-level path (route off), all four outputs and
the slots must be equal (exact top-512 row sets, ascending and -1 padded):

- the three index_topk calls of the backend's prefill warm-up
  (``warmup_prefill_kernels``: a 65-candidate consumer, a candidate-source
  Full with index metadata, a paged Full with slots; a 1 x 9 page table of
  520 visible rows) through ``dsv41.index_topk``, with the warm-up's zero
  inputs and with random ones;
- every decode capture size 1..160 requests x 6 rows (dense Full, the
  candidate source's Full with 2,048 candidate blocks, a 2,048-block
  consumer) at 64K- and 1M-token tables, and CUDA graphs of the routed call
  captured on empty rows and replayed with live and padding rows.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

_NEXT_N = 6
# Decode tables: max-model-len 65536 (the toolkit recipe's default) and
# 1048576 (a DEP8 server's max-model-len) at ratio 1 (2) are 1024 (512) and
# 16384 (8192) pages; the runtime's table adds the reservation horizon.
_TABLES = {"64k": 65536, "1m": 1048576}
_SIZES = range(1, 161)
_GRAPH_SIZES = (1, 2, 3, 4, 8, 16, 32, 64, 90, 128, 160)


def _ir():
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    return indexer_route


def _gi():
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    return gi


def _force(monkeypatch, env):
    """``env`` "1": the port forced with its kind floors lifted (the
    two-level path wherever it can serve a call); "0": main's path."""
    ir = _ir()
    monkeypatch.setattr(ir, "DECODE_FORCED", env == "1")
    monkeypatch.setattr(ir, "decode_two_level", lambda *args: True)


# ----------------------------------------------------------------- route (no GPU)


def _cand32_width(blocks):
    """cand32's widths, written out: a multiple of 8 blocks up to 128, then
    of 128."""
    return blocks > 0 and blocks % 8 == 0 and (blocks <= 128 or blocks % 128 == 0)


def _route(monkeypatch, rows=1, pages=9, blocks=None, topk=512, **kw):
    gi = _gi()
    _force(monkeypatch, kw.pop("env", "1"))
    # prefill windows' own switch (a broadcast table row below stays decode's)
    monkeypatch.setattr(_ir(), "PREFILL_FORCED", None)
    table = kw.pop("table", None)
    if table is None:
        table = torch.zeros((rows, pages), dtype=kw.pop("dtype", torch.int32))
    cache = kw.pop("cache", torch.empty((2, 64, 68), dtype=torch.uint8))
    cand = None if blocks is None else torch.zeros((rows, blocks), dtype=torch.int32)
    return gi._two_level_route(
        table,
        cache,
        cand,
        topk,
        kw.pop("process_group", None),
        kw.pop("launch_logits", gi.launch_gfx950_logits),
    )


def test_route_candidate_widths(monkeypatch):
    """The warm-up's 65 candidate blocks (the startup crash) and every other
    width cand32 cannot score fall back; the served 2,048 is routed."""
    assert not _route(monkeypatch, blocks=65)
    assert _route(monkeypatch, blocks=2048)
    for blocks in range(0, 2049):
        assert _route(monkeypatch, blocks=blocks, pages=257) == _cand32_width(
            blocks
        ), blocks


def test_route_warmup_and_decode_shapes(monkeypatch):
    # warm-up: candidate-source Full and paged Full (1 x 9 table)
    assert _route(monkeypatch)
    for ratio, ctx in ((r, c) for r in (1, 2) for c in _TABLES.values()):
        pages = ctx // ratio // 64 + 2
        for bs in _SIZES:
            rows = bs * _NEXT_N
            assert _route(monkeypatch, rows=rows, pages=pages)
            assert _route(monkeypatch, rows=rows, pages=pages, blocks=2048)


def test_route_falls_back(monkeypatch):
    gi = _gi()
    assert not _route(monkeypatch, env="0")
    assert not _route(monkeypatch, rows=4097)
    assert _route(monkeypatch, rows=4096)
    assert not _route(monkeypatch, rows=0)
    assert not _route(monkeypatch, pages=0)
    assert not _route(monkeypatch, topk=0)
    assert not _route(monkeypatch, topk=513)
    assert not _route(monkeypatch, dtype=torch.int64)
    # a prefill window's broadcast table row
    assert not _route(
        monkeypatch, table=torch.zeros((1, 9), dtype=torch.int32).expand(6, -1)
    )
    assert not _route(monkeypatch, process_group=object())
    assert not _route(monkeypatch, launch_logits=gi.launch_gfx1250_logits)
    assert not _route(monkeypatch, cache=torch.empty((2, 64, 72), dtype=torch.uint8))
    assert not _route(monkeypatch, cache=torch.empty((2, 32, 68), dtype=torch.uint8))
    # candidates of another row count (the one-level path raises)
    _force(monkeypatch, "1")
    assert not gi._two_level_route(
        torch.zeros((2, 9), dtype=torch.int32),
        torch.empty((2, 64, 68), dtype=torch.uint8),
        torch.zeros((1, 64), dtype=torch.int32),
        512,
        None,
        gi.launch_gfx950_logits,
    )


def test_route_scratch_bound(monkeypatch):
    """Long contexts: the walk's block maxima for every row at once stay
    within the one-level path's peak (tiled_index_logit_bytes)."""
    from tokenspeed_kernel.ops.attention.dsv41._metadata import tiled_index_logit_bytes

    pages = 1048576 // 64 + 2  # a 1M-token ratio-1 table
    for rows in (6, 960, 4096):
        fits = rows * pages * 8 * 4 <= tiled_index_logit_bytes(rows, pages * 64)
        assert _route(monkeypatch, rows=rows, pages=pages) == fits
    assert _route(monkeypatch, rows=960, pages=pages)
    assert not _route(monkeypatch, rows=4096, pages=pages)


# ----------------------------------------------------------------- GPU checks


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx950" not in arch:
        pytest.skip("gfx950 only")


def _spy(monkeypatch):
    """Count the calls the route sends to the two-level path."""
    gi = _gi()
    calls = []
    real = gi.run_dsv41_csa2_index_topk_two_level

    def counted(*args, **kwargs):
        calls.append(args[3].shape)
        return real(*args, **kwargs)

    monkeypatch.setattr(gi, "run_dsv41_csa2_index_topk_two_level", counted)
    return calls


def _assert_same(name, got, want):
    """Equal outputs; on a difference, the rows whose sets differ."""
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        if torch.equal(a, b):
            continue
        bad = (a != b).reshape(a.shape[0], -1).any(1).nonzero().flatten().tolist()
        raise AssertionError(
            f"{name}: output {i} differs in rows {bad[:16]} ({len(bad)})"
        )


def _warmup_inputs(content, ratio, page_stride, device="cuda"):
    """warmup_prefill_kernels' index_topk arguments (deepseek_v41.py), with
    its zero inputs or random ones of the same shapes."""
    from tokenspeed_kernel.benchmark.generators import dsv41 as gen
    from tokenspeed_kernel.ops.attention import dsv41

    g = torch.Generator(device=device).manual_seed(4123 + ratio)
    heads = 32
    pages = 9 if content == "random" else 2
    arena = torch.zeros(pages * page_stride, dtype=torch.uint8, device=device)
    cache = arena.as_strided((pages, 64, 68), (page_stride, 68, 1))
    if content == "zeros":
        table = torch.zeros((1, 9), dtype=torch.int32, device=device)
        values = torch.zeros((1, heads, 128), dtype=torch.bfloat16, device=device)
        weights = torch.zeros((1, heads), dtype=torch.bfloat16, device=device)
        cos_sin = torch.zeros((1024, 64), dtype=torch.float32, device=device)
    else:
        cache.copy_(gen._filled_cache("index", pages * 64, generator=g))
        # random: nine distinct pages; random_repeat: the warm-up's table of
        # page 0 nine times (every key repeats each 64 rows: exact ties).
        table = (
            torch.arange(9, dtype=torch.int32, device=device)[None, :]
            if content == "random"
            else torch.zeros((1, 9), dtype=torch.int32, device=device)
        )
        values = torch.randn((1, heads, 128), generator=g, device=device).bfloat16()
        weights = torch.randn((1, heads), generator=g, device=device).bfloat16()
        cos_sin = torch.rand((1024, 64), generator=g, device=device)
    visible = torch.full((1,), 520, dtype=torch.int32, device=device)
    candidates = torch.arange(65, dtype=torch.int32, device=device).unsqueeze(0)
    positions = torch.full((1,), 1023, dtype=torch.int64, device=device)
    index_q = dsv41.IndexQueryInput(
        values=values, positions=positions, cos_sin_cache=cos_sin, weight_scale=1.0
    )
    slots = dsv41.SelectionSlots(
        out=torch.empty((1, 512), dtype=torch.int32, device=device),
        positions=positions,
        requests=torch.zeros((1,), dtype=torch.int64, device=device),
        table=table,
        ratio=ratio,
        pages=pages,
    )
    calls = (
        ("consumer", candidates, 0, None, slots),
        (
            "source",
            None,
            2048,
            dsv41.new_index_metadata(table, visible, None, history_rows=(1,)),
            None,
        ),
        ("paged", None, 2048, None, slots),
    )
    return index_q, weights, cache, table, visible, calls


def _warmup_call(monkeypatch, env, x, call):
    from tokenspeed_kernel.ops.attention import dsv41

    index_q, weights, cache, table, visible, _ = x
    name, blocks, capacity, metadata, slots = call
    _force(monkeypatch, env)
    if slots is not None:
        slots = dataclasses.replace(slots, out=torch.full_like(slots.out, -7))
    out = dsv41.index_topk(
        index_q,
        weights,
        cache,
        table,
        visible,
        blocks,
        512,
        capacity,
        8,
        1,
        256,
        None,
        None,
        None,
        index_metadata=metadata,
        slots=slots,
    )
    return [t.clone() for t in out] + ([] if slots is None else [slots.out.clone()])


@pytest.mark.parametrize("page_stride", [64 * 68, 2 * 64 * 68 + 256])
@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize("content", ["zeros", "random_repeat", "random"])
@torch.inference_mode()
def test_warmup_prefill_shapes_match_one_level(
    content, ratio, page_stride, monkeypatch
):
    """The startup warm-up's three calls run with the route on (the
    65-candidate consumer used to raise in cand32) and equal the one-level
    path's outputs and slots; the two Full calls take the two-level path."""
    _gpu()
    from tokenspeed_kernel.ops.attention import dsv41

    calls = _spy(monkeypatch)
    x = _warmup_inputs(content, ratio, page_stride)
    for call in x[5]:
        if call[3] is not None:
            # a fresh metadata object a call, as the warm-up builds it
            call = (
                *call[:3],
                dsv41.new_index_metadata(x[3], x[4], None, history_rows=(1,)),
                call[4],
            )
        before = len(calls)
        two = _warmup_call(monkeypatch, "1", x, call)
        routed = len(calls) - before
        if call[3] is not None:
            call = (
                *call[:3],
                dsv41.new_index_metadata(x[3], x[4], None, history_rows=(1,)),
                call[4],
            )
        one = _warmup_call(monkeypatch, "0", x, call)
        assert len(calls) - before == routed
        assert routed == (0 if call[0] == "consumer" else 1), call[0]
        _assert_same(f"{content} ratio {ratio} {call[0]}", two, one)
        print(
            f"{content} ratio {ratio} stride {page_stride} {call[0]}: routed={routed}, "
            f"rows {int(one[1][0])}, blocks {int(one[3][0])}, equal"
        )


_KINDS = {
    # (ratio, candidate_topk, selection)
    "dense": (2, 0, "full"),
    "source": (1, 2048, "full_candidates"),
    "consumer": (1, 0, "reindex"),
}


def _decode_inputs(kind, table):
    """160 requests' decode rows (6 a request) at a ``table`` decode table."""
    from tokenspeed_kernel.benchmark.generators import dsv41 as gen

    ratio, cands, selection = _KINDS[kind]
    ctx = _TABLES[table]
    g = torch.Generator().manual_seed(160 + ratio)
    # The 1M table holds served-like histories (served decode contexts
    # reach 360K tokens) and one near the capacity.
    high = min(ctx, 400_000)
    contexts = torch.randint(_NEXT_N, high + 1, (160,), generator=g).tolist()
    # short histories too: fewer rows than topk, fewer blocks than 2048
    contexts[1::7] = [min(c, 600 * ratio) for c in contexts[1::7]]
    contexts[3::11] = [_NEXT_N] * len(contexts[3::11])
    contexts[5] = ctx - 64
    config = gen._DSV41Config("dsv41_flash_tp4", 64, 128, 512, 32, 8, 2048)
    x = gen.index_topk_inputs(
        config, contexts, _NEXT_N, ratio, selection, ctx // ratio // 64 + 2, 7101
    )
    x["candidate_topk"] = cands
    return x


def _call(x, rows, out, env, monkeypatch, gi):
    _force(monkeypatch, env)
    cand = x["candidate_blocks"]
    gi.run_dsv41_csa2_index_topk(
        x["index_q"][:rows],
        x["weights"][:rows],
        x["index_cache"],
        x["page_table"][:rows],
        x["visible"][:rows],
        None if cand is None else cand[:rows],
        512,
        x["candidate_topk"],
        8,
        max(1, rows),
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


def _outs(rows, cands):
    return (
        torch.full((rows, 512), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows, cands), -7, dtype=torch.int32, device="cuda"),
        torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
    )


@pytest.mark.parametrize("table", list(_TABLES))
@pytest.mark.parametrize("kind", list(_KINDS))
@torch.inference_mode()
def test_decode_capture_sizes_match_one_level(kind, table, monkeypatch):
    """Every decode capture size, 1..160 requests x 6 rows: routed, and equal
    to the one-level path."""
    _gpu()
    gi = _gi()
    calls = _spy(monkeypatch)
    x = _decode_inputs(kind, table)
    cands = x["candidate_topk"]
    for bs in _SIZES:
        rows = bs * _NEXT_N
        before = len(calls)
        two = _call(x, rows, _outs(rows, cands), "1", monkeypatch, gi)
        assert len(calls) == before + 1, f"{kind} bs {bs}: not routed"
        one = _call(x, rows, _outs(rows, cands), "0", monkeypatch, gi)
        _assert_same(f"{kind} bs {bs}", two, one)
    lens = one[1]
    print(
        f"{kind} {table}: {len(_SIZES)} sizes equal; at 160: rows {rows}, "
        f"lengths {int(lens.min())}..{int(lens.max())}, "
        f"table {tuple(x['page_table'].shape)}"
    )


@pytest.mark.parametrize("table", list(_TABLES))
@pytest.mark.parametrize("kind", list(_KINDS))
@torch.inference_mode()
def test_decode_graph_replay_matches_one_level(kind, table, monkeypatch):
    """The routed call captured in a CUDA graph on empty rows (the capture's
    -1 tables and zero lengths), then replayed with live requests and padding
    rows, equals the one-level path on the same inputs."""
    _gpu()
    gi = _gi()
    x = _decode_inputs(kind, table)
    cands = x["candidate_topk"]
    width = x["page_table"].shape[1]
    for bs in _GRAPH_SIZES:
        rows = bs * _NEXT_N
        live = max(1, bs - 1) * _NEXT_N  # the bucket's last request pads
        cand = x["candidate_blocks"]
        static = {
            "index_q": torch.zeros_like(x["index_q"][:rows]),
            "weights": torch.zeros_like(x["weights"][:rows]),
            "index_cache": x["index_cache"],
            "page_table": torch.full(
                (rows, width), -1, dtype=torch.int32, device="cuda"
            ),
            "visible": torch.zeros((rows,), dtype=torch.int32, device="cuda"),
            "candidate_blocks": (
                None if cand is None else torch.full_like(cand[:rows], -1)
            ),
            "candidate_topk": cands,
        }
        out = _outs(rows, cands)
        _call(static, rows, out, "1", monkeypatch, gi)  # compile, as warm-up does
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _call(static, rows, out, "1", monkeypatch, gi)
        for name in ("index_q", "weights", "page_table", "visible", "candidate_blocks"):
            if static[name] is not None:
                static[name][:live].copy_(x[name][:live])
        graph.replay()
        torch.cuda.synchronize()
        two = [t.clone() for t in out]
        one = _call(static, rows, _outs(rows, cands), "0", monkeypatch, gi)
        _assert_same(f"{kind} graph bs {bs}", two, one)
        assert bool((two[1][live:] == 0).all()) and bool((two[0][live:] == -1).all())
        del graph
    print(f"{kind} {table}: graphs {list(_GRAPH_SIZES)} replay equal")
