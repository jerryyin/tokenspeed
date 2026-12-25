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

"""The gfx950 prefill32 scorer of shared-table (prefill window) rows.

Where the prefill indexer's port runs (``indexer_route.prefill_port``: its
region table, or TOKENSPEED_DSV41_PREFILL_INDEX=1) prefill32 scores a prefill
window's tiles at the shapes ``indexer_route.prefill_scorer32`` takes, with
rows a workgroup and KV splits in the walk's 32x32x64 heads-in-M arithmetic
instead of the 4-query qtile scorer; the tests here call it directly
(``dsv41_index_prefill32_gfx950``, or the window's one-level path with the
port's ``prefill32`` at every tile). Its logits are checked against an FP64 reference
of the same arithmetic (exact E2M1 x E8M0 products, relu, head weights, head
sum) within 2**-17 of the key's sum_h |w_h| relu(q_h . k), the walk32 test's
bound (FP32 rounding of the MFMA's 128-product sums and the 32-head sum); its
top-512 rows (and the candidate source's 2,048 blocks) against the default
qtile path: every row's set must be equal, except rows whose differing keys
tie with the row's 512th logit within that bound (both scorers round the head
sum differently, so either may pick any of the tied keys).

The port's other path, the decode build's two-level selection (walk32 block
maxima, fused select with rescoring; ``run_dsv41_csa2_index_topk_two_level``,
called directly), is checked against the qtile path the same way.

``TOKENSPEED_PREFILL32_SERVED=1`` adds the set comparisons at the served chunk
(8,192 rows at positions 147,456 and 294,912).
"""

from __future__ import annotations

import os
import re

import pytest
import torch

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

from tokenspeed_kernel._triton import gluon, triton  # noqa: E402

_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_REL_TOL = 2.0**-17


def _walk32():
    return pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32"
    )


# ----------------------------------------------------------------- compile (no GPU)


@pytest.mark.parametrize("rows", [3, 4])
def test_prefill32_compiles_without_spills(rows):
    walk = _walk32()
    fn = walk.gluon_dsv41_index_prefill32_gfx950
    constants = {"ROWS": rows, "SEG_TILES": 64, "NUM_WARPS": 2}
    pointers = {
        "q": "*u8",
        "q_scales": "*u8",
        "weights": "*fp32",
        "index_k_cache": "*u8",
        "visible": "*i32",
        "page_table": "*i32",
        "logits": "*fp32",
    }
    signature = {n: "i32" for n in fn.arg_names if n not in constants}
    signature.update(pointers)
    attrs = {
        (fn.arg_names.index(n),): [["tt.divisibility", 16]]
        for n in signature
        if signature[n].startswith("*") or n == "page_stride_bytes"
    }
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constants, attrs=attrs
    )
    compiled = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 2, "enable_fp_fusion": False},
    )
    asm = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert re.search(r"\.vgpr_spill_count:\s+0\b", asm)
    assert re.search(r"; ScratchSize: 0\b", asm)
    vgprs = int(re.search(r"; NumVgprs: (\d+)", asm).group(1))
    occupancy = int(re.search(r"; Occupancy: (\d+)", asm).group(1))
    print(f"prefill32 rows={rows}: {vgprs} VGPRs, occupancy {occupancy}")
    if os.environ.get("PREFILL32_ASM_DIR"):
        with open(
            os.path.join(os.environ["PREFILL32_ASM_DIR"], f"prefill32-rows{rows}.s"),
            "w",
        ) as f:
            f.write(asm)


def test_prefill32_needs_the_port(monkeypatch):
    """prefill32 scores only the windows the port serves: the scorer's
    ``prefill32`` is off unless the call is a window ``prefill_port`` takes."""
    import inspect

    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        indexer,
        indexer_route,
    )

    for fn in (gi.launch_gfx950_logits, indexer.dsv41_index_logits_gfx950):
        assert inspect.signature(fn).parameters["prefill32"].default is False
    shared = torch.zeros((1, 2368), dtype=torch.int32).expand(8192, -1)
    monkeypatch.setattr(indexer_route, "PREFILL_FORCED", None)
    assert not gi._prefill_window_port(shared, None, 0)
    monkeypatch.setattr(indexer_route, "PREFILL_FORCED", True)
    assert gi._prefill_window_port(shared, None, 0)
    assert not gi._prefill_window_port(shared.contiguous(), None, 0)
    monkeypatch.setattr(indexer_route, "PREFILL_FORCED", False)
    assert not gi._prefill_window_port(shared, None, 0)


# ----------------------------------------------------------------- GPU checks


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx950" not in arch:
        pytest.skip("gfx950 only")


def make_window(start, chunk, ratio, selection="full", seed=7401):
    """One request's prefill window (the prefill suite's inputs,
    generators.dsv41.index_topk_inputs with shared_table): ``chunk`` rows at
    positions start .. start + chunk - 1, the table as wide as the request's
    compressed history; packed as the gfx950 scorers read them."""
    from tokenspeed_kernel.benchmark.generators import dsv41 as gen
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    config = gen._DSV41Config("dsv41_flash_tp4", 64, 128, 512, 32, 8, 2048)
    table_pages = -(-((start + chunk) // ratio) // 64)
    x = gen.index_topk_inputs(
        config,
        [start + chunk],
        chunk,
        ratio,
        selection,
        table_pages,
        seed,
        shared_table=True,
    )
    values, scales, folded = gi._pack_index_q(x["index_q"], x["weights"], None, None)
    x.update(values=values, scales=scales, folded=folded)
    x["cache_2d"] = x["index_cache"].flatten(1)
    return x


def _decode(codes, scale_bytes):
    """E2M1 codes [..., 64] u8 and E8M0 scales [..., 4] u8 -> FP64 [..., 128]."""
    lut = torch.tensor(
        _E2M1 + [-v for v in _E2M1], dtype=torch.float64, device=codes.device
    )
    lo = lut[(codes & 15).long()]
    hi = lut[(codes >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).flatten(-2)
    scale = torch.exp2(scale_bytes.to(torch.float64) - 127.0)
    return (vals.unflatten(-1, (4, 32)) * scale[..., None]).flatten(-2)


def reference_logits(x):
    """FP64 logits [rows, width] (-inf at and past a row's visible count) and
    the bound S (sum_h |w_h| relu(q_h . k)) of every column."""
    values, scales, folded = x["values"], x["scales"], x["folded"]
    cache, table, visible = x["cache_2d"], x["page_table"], x["visible"]
    rows = values.shape[0]
    q = _decode(values, scales.view(torch.uint8).reshape(rows, 32, 4))
    w = folded.to(torch.float64)
    width = table.shape[1] * 64
    ref = torch.full((rows, width), -torch.inf, dtype=torch.float64, device=q.device)
    bound = torch.zeros((rows, width), dtype=torch.float64, device=q.device)
    pages = table[0].long()
    for p0 in range(0, pages.numel(), 64):
        data = cache[pages[p0 : p0 + 64]]
        k = _decode(
            data[:, : 64 * 64].reshape(-1, 64), data[:, 64 * 64 :].reshape(-1, 4)
        )
        cols = slice(p0 * 64, p0 * 64 + k.shape[0])
        for r0 in range(0, rows, 256):
            rr = slice(r0, r0 + 256)
            dots = torch.einsum("rhd,nd->rhn", q[rr], k).clamp_min(0)
            ref[rr, cols] = (dots * w[rr, :, None]).sum(1)
            bound[rr, cols] = (dots * w[rr, :, None].abs()).sum(1)
    col = torch.arange(width, device=q.device)
    live = col[None, :] < visible.long()[:, None]
    return torch.where(live, ref, -torch.inf), torch.where(live, bound, 0)


def score(x, scorer, monkeypatch, rows=slice(None)):
    """The shared-table scorer's logits of ``rows`` (NaN where it writes
    nothing). One launch addresses its logits with int32 offsets, so a caller
    scores a long window's rows a slice at a time."""
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    values = x["values"][rows]
    out = torch.full(
        (values.shape[0], x["page_table"].shape[1] * 64), float("nan"), device="cuda"
    )
    if scorer == "prefill32":
        _walk32().dsv41_index_prefill32_gfx950(
            values,
            x["scales"][rows],
            x["folded"][rows],
            x["cache_2d"],
            x["page_table"][rows],
            x["visible"][rows],
            out,
        )
        return out
    gi.launch_gfx950_logits(
        values,
        x["scales"][rows],
        x["folded"][rows],
        x["cache_2d"],
        x["page_table"][rows],
        x["visible"][rows],
        None,
        out,
        256,
        None,
    )
    return out


def select(x, scorer, candidates, monkeypatch):
    """The window's top-512 rows with ``scorer``: qtile (main's one-level
    path), prefill32 (the one-level path with prefill32 at every tile) or
    two_level (``run_dsv41_csa2_index_topk_two_level``, called directly)."""
    import functools

    from tokenspeed_kernel.ops.attention.dsv41 import gluon as gb  # noqa: F401
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    # the window's own path below, not the region table's
    monkeypatch.setattr(indexer_route, "PREFILL_FORCED", False)
    rows = x["values"].shape[0]
    out = (
        torch.empty((rows, 512), dtype=torch.int32, device="cuda"),
        torch.empty((rows,), dtype=torch.int32, device="cuda"),
        torch.empty((rows, candidates), dtype=torch.int32, device="cuda"),
        torch.empty((rows,), dtype=torch.int32, device="cuda"),
    )
    args = (
        x["index_q"],
        x["weights"],
        x["index_cache"],
        x["page_table"],
        x["visible"],
        None,
        512,
        candidates,
        8,
        min(8192, rows),
        256,
        None,
        out,
        None,
    )
    if scorer == "two_level":
        gi.run_dsv41_csa2_index_topk_two_level(*args)
        return [t.clone() for t in out]
    launch = gi.launch_gfx950_logits
    if scorer == "prefill32":
        monkeypatch.setattr(indexer_route, "prefill_scorer32", lambda rows, keys: True)
        launch = functools.partial(gi.launch_gfx950_logits, prefill32=True)
    gi.run_dsv41_csa2_index_topk(
        *args,
        launch_logits=launch,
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


def check_sets(x, candidates, monkeypatch, other="prefill32"):
    """qtile's and ``other``'s top-512 sets per row: equal, or differing only
    in keys that tie with the row's 512th qtile logit within the bound."""
    one, one_n, one_b, one_bn = select(x, "qtile", candidates, monkeypatch)
    two, two_n, two_b, two_bn = select(x, other, candidates, monkeypatch)
    assert torch.equal(one_n, two_n)
    stats = {"rows": one.shape[0], "rows_equal": 0, "rows_tie": 0, "keys_swapped": 0}
    for row in range(one.shape[0]):
        a = set(one[row, : int(one_n[row])].tolist())
        b = set(two[row, : int(two_n[row])].tolist())
        if a == b:
            stats["rows_equal"] += 1
            continue
        vis = int(x["visible"][row])
        lg = score(x, "qtile", monkeypatch, slice(row, row + 1))[0, :vis]
        kth = lg.topk(min(512, vis)).values[-1]
        diff = torch.tensor(sorted(a ^ b), device="cuda")
        gap = (lg[diff] - kth).abs().double()
        scale = lg[diff].abs().double().max() + kth.abs().double()
        assert bool(
            (gap <= _REL_TOL * scale + 1e-30).all()
        ), f"row {row}: {len(a ^ b) // 2} keys differ, not boundary ties"
        stats["rows_tie"] += 1
        stats["keys_swapped"] += len(a - b)
    if candidates:
        stats["candidate_rows_equal"] = sum(
            int(
                set(one_b[r, : int(one_bn[r])].tolist())
                == set(two_b[r, : int(two_bn[r])].tolist())
            )
            for r in range(one.shape[0])
        )
    return stats


# (start, chunk, ratio): a first chunk, partial row groups, several KV splits.
_WINDOWS = [(0, 300, 2), (70000, 257, 2), (20000, 1000, 1), (4096, 4099, 1)]


@pytest.mark.parametrize("start,chunk,ratio", _WINDOWS)
def test_prefill32_logits_match_reference(start, chunk, ratio, monkeypatch):
    _gpu()
    x = make_window(start, chunk, ratio)
    got = score(x, "prefill32", monkeypatch)
    ref, bound = reference_logits(x)
    vis = x["visible"].long()
    col = torch.arange(got.shape[1], device="cuda")
    written = col[None, :] < ((vis + 7) // 8 * 8)[:, None]
    g = got.double()
    assert not torch.isnan(g[written]).any(), "a column below the block end unwritten"
    assert torch.isnan(g[~written]).all(), "a column past the block end written"
    both_inf = torch.isinf(g) & torch.isinf(ref) & (g == ref)
    err = torch.where(both_inf, 0.0, (g - ref).abs())[written]
    assert bool((err <= _REL_TOL * bound[written] + 1e-30).all()), "logits off"
    live = col[None, :] < vis[:, None]
    worst = float(((g - ref).abs()[live] / (bound[live] + 1e-30)).max())
    equal = int((g[live] == ref[live].float().double()).sum())
    print(
        f"prefill32 s{start} c{chunk} r{ratio}: {int(live.sum())} logits, "
        f"max err/S {worst:.3g}, {equal} bit-equal"
    )


@pytest.mark.parametrize("other", ["prefill32", "two_level"])
@pytest.mark.parametrize("start,chunk,ratio", _WINDOWS)
def test_prefill_variant_selects_qtile_rows(start, chunk, ratio, other, monkeypatch):
    _gpu()
    selection, candidates = ("full", 0) if ratio == 2 else ("full_candidates", 2048)
    x = make_window(start, chunk, ratio, selection)
    stats = check_sets(x, candidates, monkeypatch, other)
    print(f"{other} s{start} c{chunk} r{ratio}: {stats}")


@pytest.mark.parametrize("other", ["prefill32", "two_level"])
@pytest.mark.parametrize("start,ratio", [(147456, 2), (294912, 2), (147456, 1)])
def test_served_prefill_variant_selects_qtile_rows(start, ratio, other, monkeypatch):
    _gpu()
    if os.environ.get("TOKENSPEED_PREFILL32_SERVED") != "1":
        pytest.skip("TOKENSPEED_PREFILL32_SERVED not set")
    selection, candidates = ("full", 0) if ratio == 2 else ("full_candidates", 2048)
    x = make_window(start, 8192, ratio, selection)
    stats = check_sets(x, candidates, monkeypatch, other)
    print(f"served {other} s{start} r{ratio}: {stats}")


# (start, chunk, ratio): windows whose block maxima for all rows at once
# exceed the one-level path's peak scratch, so the two-level path runs them
# in row tiles (two and two).
_TILED = [(1040384, 4096, 2), (262144, 8192, 1)]


@pytest.mark.parametrize("start,chunk,ratio", _TILED)
def test_two_level_window_past_the_peak_runs_in_row_tiles(
    start, chunk, ratio, monkeypatch
):
    """The two-level path keeps a long window's FP32 block maxima within
    tiled_index_logit_bytes by walking and selecting it in row tiles; the
    sets equal the qtile path's (ties within the bound counted)."""
    _gpu()
    from tokenspeed_kernel.ops.attention.dsv41._metadata import (
        tiled_index_logit_bytes,
    )

    selection, candidates = ("full", 0) if ratio == 2 else ("full_candidates", 2048)
    x = make_window(start, chunk, ratio, selection)
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_route import (
        two_level_short_keys,
    )

    columns = x["page_table"].shape[1] * 64
    peak = tiled_index_logit_bytes(chunk, columns)
    # a row's block maxima and its short-row token logits (rows of at most
    # two_level_short_keys keys select from those)
    short = min(two_level_short_keys(candidates > 0), columns)
    tile = peak // ((columns // 8 + short) * 4) // 6 * 6
    assert chunk * (columns // 8) * 4 > peak and 1 < -(-chunk // tile) <= 4
    stats = check_sets(x, candidates, monkeypatch, "two_level")
    assert stats["rows_equal"] + stats["rows_tie"] == chunk
    if candidates:
        assert stats["candidate_rows_equal"] == chunk
    print(f"two_level tiles of {tile} rows, s{start} c{chunk} r{ratio}: {stats}")


# (start, chunk, ratio): windows whose rows are all short (2-chunk and 1-chunk
# token logits) and windows with only their first rows short or none.
_SHORT_WINDOWS = [
    (32768, 8, 2),
    (8192, 512, 2),
    (0, 8192, 2),
    (8192, 8, 1),
    (2048, 2048, 1),
    (49152, 8, 2),
    (73728, 2048, 1),
]


@pytest.mark.parametrize("start,chunk,ratio", _SHORT_WINDOWS)
def test_two_level_short_rows_window_runs_in_one_tile(start, chunk, ratio, monkeypatch):
    """A prefill window that fits the one-level peak with its rows' token
    logits runs in one tile (one walk), and its short rows select exactly
    what the block path selects (short rows off: ``two_level_short_keys`` 0), bit for
    bit; a window whose table is wider than the short limit (s32768 r2,
    s8192 r1: only the first rows short; s49152 r2, s73728 r1: none) takes no
    token buffer and walks exactly as with short rows off."""
    _gpu()
    import tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32 as w32

    selection, candidates = ("full", 0) if ratio == 2 else ("full_candidates", 2048)
    x = make_window(start, chunk, ratio, selection)
    calls = []
    real = w32.dsv41_index_walk32_gfx950

    def counted(*args, **kwargs):
        calls.append(int(args[0].shape[0]))
        return real(*args, **kwargs)

    monkeypatch.setattr(w32, "dsv41_index_walk32_gfx950", counted)
    short = select(x, "two_level", candidates, monkeypatch)
    assert calls == [chunk], calls
    import tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_two_level as m

    monkeypatch.setattr(m, "two_level_short_keys", lambda source=False: 0)
    block = select(x, "two_level", candidates, monkeypatch)
    for i, (a, b) in enumerate(zip(short, block)):
        assert torch.equal(a, b), f"output {i}"
    print(
        f"short rows window s{start} c{chunk} r{ratio}: one tile, equal to the block path"
    )


def test_prefill_two_level_route_needs_the_port(monkeypatch):
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    cache = torch.empty((2, 64, 68), dtype=torch.uint8)
    # 8 rows over 262,144 keys: a corner of the two-level selection
    shared = torch.zeros((1, 4096), dtype=torch.int32).expand(8, -1)
    paged = torch.zeros((8, 4), dtype=torch.int32)
    route = lambda t, topk=512: gi._two_level_route(  # noqa: E731
        t, cache, None, topk, None, gi.launch_gfx950_logits
    )
    monkeypatch.setattr(indexer_route, "DECODE_FORCED", None)
    monkeypatch.setattr(indexer_route, "PREFILL_FORCED", None)
    assert not route(shared) and not route(paged)
    monkeypatch.setattr(indexer_route, "PREFILL_FORCED", True)
    assert route(shared) and not route(paged)
    # below the corners: the port's one-level path
    assert not route(torch.zeros((1, 4), dtype=torch.int32).expand(8, -1))
    assert not route(torch.zeros((1, 4096), dtype=torch.int32).expand(8193, -1))
    # the shapes the kernels serve bound prefill windows too
    assert not route(torch.zeros((1, 4096), dtype=torch.int64).expand(8, -1))
    assert not route(torch.zeros((1, 0), dtype=torch.int32).expand(8, -1))
    assert not route(shared, topk=0) and not route(shared, topk=513)
    # a served window past the one-level peak (8,192 rows at start 294,912,
    # ratio 2: 2,368 pages) stays routed: the two-level path runs it in row
    # tiles whose block maxima stay within that peak
    assert route(torch.zeros((1, 2368), dtype=torch.int32).expand(8192, -1))
    monkeypatch.setattr(indexer_route, "PREFILL_FORCED", False)
    monkeypatch.setattr(indexer_route, "DECODE_FORCED", True)
    monkeypatch.setattr(indexer_route, "decode_two_level", lambda *args: True)
    assert route(paged) and not route(shared)
