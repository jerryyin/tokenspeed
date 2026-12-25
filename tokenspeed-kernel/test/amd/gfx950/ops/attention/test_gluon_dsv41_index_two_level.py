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

"""The gfx950 fused two-level select.

References, all exact: the selection is checked against a torch selection of
the same logits the kernel selects from (the walk's arithmetic, recomputed by
``dsv41_index_cand32_gfx950`` over every visible block), ties to the lower
position, so the kernel must return exactly that set; against TokenSpeed's
one-level path (its own scorer, whose sums may round differently) the sets
must be equal except rows tied with the 512th logit within 2**-17 of their
magnitude (counted). The rescored logits must equal the walk's block maxima
bit for bit (the same arithmetic in both kernels).

``TOKENSPEED_WALK32_CONTEXTS`` (a JSON list of per-request contexts) adds the
checks at that shape (the served decode step: 90 requests x 6 rows).
"""

from __future__ import annotations

import json
import os
import re

import pytest
import torch

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

from tokenspeed_kernel._triton import gluon, triton  # noqa: E402

_NEXT_N = 6
_REL_TOL = 2.0**-17


def _mod():
    return pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_two_level"
    )


def _compile(fn, constants, pointers, num_warps):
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
        options={"num_warps": num_warps, "enable_fp_fusion": False},
    )
    asm = compiled.asm["amdgcn"]
    if os.environ.get("WALK32_ASM_DIR"):
        name = fn.__name__ + "".join(f"-{k}{v}" for k, v in constants.items())
        with open(os.path.join(os.environ["WALK32_ASM_DIR"], name + ".s"), "w") as f:
            f.write(asm)

    def fact(pattern):
        return int(re.search(pattern, asm).group(1))

    facts = {
        "vgprs": fact(r"; NumVgprs: (\d+)"),
        "agprs": fact(r"; NumAgprs: (\d+)"),
        "sgprs": fact(r"; TotalNumSgprs: (\d+)"),
        "occupancy": fact(r"; Occupancy: (\d+)"),
        "scratch": fact(r"; ScratchSize: (\d+)"),
        "spills": fact(r"\.vgpr_spill_count:\s+(\d+)"),
        "sgpr_spills": fact(r"\.sgpr_spill_count:\s+(\d+)"),
        "lds_bytes": int(compiled.metadata.shared),
    }
    return asm, facts


# ----------------------------------------------------------------- compile (no GPU)


@pytest.mark.parametrize("warps,e", [(16, 8), (8, 8)])
@pytest.mark.parametrize("tiles", [1, 2])
@pytest.mark.parametrize("emit", [False, True])
@pytest.mark.parametrize("short", [0, 8192, 16384])
def test_two_level_compiles_without_spills(emit, tiles, warps, e, short):
    m = _mod()
    constants = {
        "EMIT_CANDIDATES": emit,
        "NUM_WARPS": warps,
        "E": e,
        "KB": m._KB,
        "SUPERSET": m._SUPERSET,
        "TILES": tiles,
        "SHORT": short,
    }
    pointers = {
        "q": "*u8",
        "q_scales": "*u8",
        "weights": "*fp32",
        "index_k_cache": "*u8",
        "visible": "*i32",
        "page_table": "*i32",
        "block_max": "*fp32",
        "row_out": "*i32",
        "row_lens": "*i32",
        "cand_out": "*i32",
        "cand_lens": "*i32",
        "order": "*i32",
        "tokens": "*fp32",
    }
    asm, facts = _compile(
        m.gluon_dsv41_index_two_level_gfx950, constants, pointers, warps
    )
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert facts["spills"] == 0 and facts["scratch"] == 0
    print(
        f"two_level emit={emit} tiles={tiles} warps={warps} E={e} short={short}: {facts}"
    )


def test_row_order_compiles():
    m = _mod()
    asm, facts = _compile(
        m.gluon_dsv41_index_row_order_gfx950,
        {"BLOCK": m._ORDER_BLOCK, "NUM_WARPS": m._ORDER_WARPS},
        {"visible": "*i32", "order": "*i32"},
        m._ORDER_WARPS,
    )
    assert facts["spills"] == 0 and facts["scratch"] == 0
    print(f"row_order: {facts}")


# ----------------------------------------------------------------- GPU checks


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx950" not in arch:
        pytest.skip("gfx950 only")


def _walk_tests():
    """The walk32 test module (inputs, walk, one-level comparison)."""
    import importlib.util

    path = os.path.join(os.path.dirname(__file__), "test_gluon_dsv41_index_walk32.py")
    spec = importlib.util.spec_from_file_location("_walk32_tests", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _order64(values, positions):
    """int64 keys ordering (value descending, position ascending); -inf and
    NaN rank below every live value."""
    bits = values.contiguous().view(torch.int32).to(torch.int64)
    key = torch.where(bits < 0, ~bits, bits | (1 << 31)) & 0xFFFFFFFF
    live = values > -torch.inf
    key = torch.where(live, key, 0)
    return (key << 31) | (0x7FFFFFFF - positions.to(torch.int64)), live


def _exact_top(values, positions, k):
    """Per row: the set of ``positions`` of the k best live values (value
    descending, position ascending), as sorted lists."""
    key, live = _order64(values, positions)
    out = []
    for row in range(values.shape[0]):
        n = min(k, int(live[row].sum()))
        if n == 0:
            out.append([])
            continue
        idx = key[row].topk(n).indices
        out.append(sorted(positions[row, idx].tolist()))
    return out


def _walk_logits(x):
    """Every visible row's logit with the walk's arithmetic (cand32 over all
    blocks): [rows, capacity] FP32, -inf past the visible rows."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32 import (
        dsv41_index_cand32_gfx950,
    )

    rows = x["values"].shape[0]
    blocks = x["page_table"].shape[1] * 8
    cand = (
        torch.arange(blocks, dtype=torch.int32, device="cuda")[None, :]
        .expand(rows, blocks)
        .contiguous()
    )
    logits = torch.empty((rows, blocks * 8), dtype=torch.float32, device="cuda")
    dsv41_index_cand32_gfx950(
        x["values"],
        x["scales"],
        x["folded"],
        x["cache_2d"],
        x["page_table"],
        x["visible"],
        cand,
        logits,
    )
    return logits


def _run_fused(x, candidates=0, short=0, walk_order=False):
    """The walk then the fused select; ``short`` > 0: the walk also writes
    the token logits of rows of at most ``short`` keys and the select reads
    them; ``walk_order``: the walk's launch writes the row order."""
    m = _mod()
    w = _walk_tests()
    walk = w._walk32()
    rows = x["values"].shape[0]
    block_max = torch.full(
        (rows, x["page_table"].shape[1] * 8), float("nan"), device="cuda"
    )
    width = min(short, x["page_table"].shape[1] * 64)
    tokens = torch.full((rows, width), float("nan"), device="cuda") if short else None
    order = (
        torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        if walk_order
        else None
    )
    walk.dsv41_index_walk32_gfx950(
        x["values"],
        x["scales"],
        x["folded"],
        x["cache_2d"],
        x["page_table"],
        x["visible"],
        block_max,
        _NEXT_N,
        tokens=tokens,
        order=order,
        short_keys=short,
    )
    row_out = torch.full((rows, 512), -7, dtype=torch.int32, device="cuda")
    row_lens = torch.full((rows,), -7, dtype=torch.int32, device="cuda")
    cand_out = cand_lens = None
    if candidates:
        cand_out = torch.full((rows, candidates), -7, dtype=torch.int32, device="cuda")
        cand_lens = torch.full((rows,), -7, dtype=torch.int32, device="cuda")
    m.dsv41_index_two_level_select_gfx950(
        x["values"],
        x["scales"],
        x["folded"],
        x["cache_2d"],
        x["page_table"],
        x["visible"],
        block_max,
        row_out,
        row_lens,
        cand_out,
        cand_lens,
        candidates,
        tokens=tokens,
        order=order,
        short_keys=short,
    )
    return block_max, row_out, row_lens, cand_out, cand_lens


def check_fused_exact(x, candidates=0, short=0, walk_order=False):
    """The fused select against exact torch selections of the walk's own
    logits; the rescored logits' block maxima against the walk's maxima,
    bit for bit. Returns counts."""
    block_max, row_out, row_lens, cand_out, cand_lens = _run_fused(
        x, candidates, short, walk_order
    )
    logits = _walk_logits(x)
    rows, width = logits.shape
    nb = ((x["visible"].long().clamp(0, width) + 7) // 8).tolist()
    maxima = logits.view(rows, width // 8, 8).amax(-1)
    for row in range(rows):
        got, ref = block_max[row, : nb[row]], maxima[row, : nb[row]]
        assert torch.equal(got, ref), f"row {row}: walk maxima != rescored maxima"
    pos = torch.arange(width, device="cuda")[None, :].expand(rows, width)
    ref = _exact_top(logits, pos, 512)
    for row in range(rows):
        n = int(row_lens[row])
        assert n == len(ref[row]), f"row {row}: count {n} != {len(ref[row])}"
        assert row_out[row, :n].tolist() == ref[row], f"row {row}: rows differ"
        assert bool((row_out[row, n:] == -1).all()), f"row {row}: padding"
    stats = {"rows": rows, "rows_exact": rows, "blocks": sum(nb)}
    if candidates:
        bpos = torch.arange(width // 8, device="cuda")[None, :].expand(rows, -1)
        for row in range(rows):
            n_b = nb[row]
            newest_ok = n_b > 0 and bool(maxima[row, n_b - 1] > -torch.inf)
            others = maxima[row : row + 1, : max(n_b - 1, 0)]
            k = candidates - int(newest_ok)
            want = _exact_top(others, bpos[row : row + 1, : others.shape[1]], k)[0]
            if newest_ok:
                want = want + [n_b - 1]
            n = int(cand_lens[row])
            assert n == len(want), f"row {row}: {n} candidates != {len(want)}"
            assert cand_out[row, :n].tolist() == want, f"row {row}: candidates differ"
            assert bool((cand_out[row, n:] == -1).all())
        stats["candidate_rows_exact"] = rows
    return stats


_SMALL = [70, 700, 4100, 9000, 20000, 33333]
# Rows past the resident width (8192 blocks): streamed chunks.
_LONG = [70, 140000, 300000, 600]


@pytest.mark.parametrize("shape", ["small", "long"])
@pytest.mark.parametrize("ratio", [2, 1])
def test_fused_select_is_exact(ratio, shape):
    _gpu()
    w = _walk_tests()
    contexts = _SMALL if shape == "small" else _LONG
    x = w.make_inputs(contexts, ratio, "full" if ratio == 2 else "full_candidates")
    print(shape, ratio, check_fused_exact(x, 0 if ratio == 2 else 2048))


def test_consumer_select_takes_the_radix_select(monkeypatch):
    """The two-level path's consumers (cand32, then the select) take the
    one-read radix select at 288+ candidate rows (the one-level path's selects
    keep the row select), and select the same rows as the row select."""
    _gpu()
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer as amd

    w = _walk_tests()
    # 48 requests x 6 rows = 288 consumer rows over 2,048 candidate blocks.
    x = w.make_inputs(_SMALL * 8, 1, "reindex")
    rows = x["values"].shape[0]
    assert rows == 288
    calls = []
    launch = amd._launch_radix_select

    def spy(*args, **kwargs):
        calls.append(tuple(args[0].shape))
        return launch(*args, **kwargs)

    monkeypatch.setattr(amd, "_launch_radix_select", spy)

    def run():
        out = (
            torch.empty((rows, 512), dtype=torch.int32, device="cuda"),
            torch.empty((rows,), dtype=torch.int32, device="cuda"),
            torch.empty((rows, 0), dtype=torch.int32, device="cuda"),
            torch.empty((rows,), dtype=torch.int32, device="cuda"),
        )
        gi.run_dsv41_csa2_index_topk_two_level(
            x["index_q"], x["weights"], x["index_cache"], x["page_table"],
            x["visible"], x["candidate_blocks"], 512, 0, 8, 256, 256, None, out,
            None, next_n=_NEXT_N,
        )  # fmt: skip
        return out

    radix = run()
    assert calls == [(rows, x["candidate_blocks"].shape[1] * 8)]
    calls.clear()
    # the row select, for the reference
    monkeypatch.setattr(amd, "radix_select_acts", lambda *args, **kwargs: False)
    row_select = run()
    assert not calls
    assert torch.equal(radix[1], row_select[1])
    assert torch.equal(radix[0], row_select[0])


def test_prefill_windows_take_eight_waves():
    """two_level_warps: a prefill window's shared page-table row (stride 0)
    takes _PREFILL_WARPS (8) waves a row, per-row tables (decode, verify)
    _WARPS (16)."""
    m = _mod()
    per_row = torch.zeros((4, 3), dtype=torch.int32)
    shared = torch.zeros((1, 3), dtype=torch.int32).expand(4, 3)
    assert m.two_level_warps(shared) == m._PREFILL_WARPS == 8
    assert m.two_level_warps(per_row) == m._WARPS == 16
    assert m.two_level_warps(per_row[:1]) == m._WARPS


@pytest.mark.parametrize("shape", ["small", "long"])
@pytest.mark.parametrize("ratio", [2, 1])
def test_fused_select_is_exact_at_eight_waves(ratio, shape, monkeypatch):
    """The fused select at 8 waves a row (prefill windows' default) is the
    exact torch top-512 of the walk's logits, resident and streamed rows."""
    _gpu()
    monkeypatch.setattr(_mod(), "two_level_warps", lambda table: 8)
    w = _walk_tests()
    contexts = _SMALL if shape == "small" else _LONG
    x = w.make_inputs(contexts, ratio, "full" if ratio == 2 else "full_candidates")
    print(shape, ratio, check_fused_exact(x, 0 if ratio == 2 else 2048))


# Visible keys around the short-row limits (512 = topk; 8,192 = one resident
# chunk and the candidate source's limit; 16,384 = two streamed chunks, the
# largest SHORT), as contexts: ratio 2 sees (position + 1) // 2 keys.
_SHORT_EDGES = {
    2: [
        6,
        7,
        200,
        1020,
        1024,
        1026,
        1030,
        2000,
        16380,
        16384,
        16386,
        16390,
        24000,
        32762,
        32768,
        32770,
        32776,
        40000,
    ],
    1: [6, 9, 509, 512, 515, 1000, 8190, 8192, 8195, 8200, 16380, 16384, 16390, 30000],
}


@pytest.mark.parametrize("short", [8192, 16384])
@pytest.mark.parametrize("walk_order", [False, True])
@pytest.mark.parametrize("ratio", [2, 1])
def test_short_rows_select_exact(ratio, walk_order, short):
    """Rows of at most ``short`` keys selected from the walk's token logits
    (the short rows' path; the candidate source's rows up to 8,192 keys) select exactly the torch top-512 of the walk's logits,
    and every output equals the block path's bit for bit; rows above the
    limit take the block path in the same launch."""
    _gpu()
    w = _walk_tests()
    x = w.make_inputs(
        _SHORT_EDGES[ratio], ratio, "full" if ratio == 2 else "full_candidates"
    )
    cands = 0 if ratio == 2 else 2048
    stats = check_fused_exact(x, cands, short=short, walk_order=walk_order)
    short_out = _run_fused(x, cands, short=short, walk_order=walk_order)[1:]
    long_out = _run_fused(x, cands)[1:]
    for a, b in zip(short_out, long_out):
        if a is not None:
            assert torch.equal(a, b)
    vis = x["visible"].long()
    limit = short if ratio == 2 else min(short, 8192)
    stats["short_rows"] = int((vis <= limit).sum())
    stats["streamed_rows"] = int(((vis > 8192) & (vis <= limit)).sum())
    stats["all_live_rows"] = int((vis <= 512).sum())
    print(
        f"short {short} ratio {ratio} walk_order={walk_order}:",
        stats,
        "short == block path",
    )


@pytest.mark.parametrize("rows", [6, 12, 96, 540, 960, 3000])
def test_walk_row_order_is_longest_first(rows):
    """The row order the walk's launch writes (extra programs) equals the
    row-order kernel's: torch's stable sort of the clamped lengths,
    descending; the walk's maxima are unchanged by it."""
    _gpu()
    w = _walk_tests()
    walk = w._walk32()
    g = torch.Generator().manual_seed(rows)
    contexts = torch.randint(6, 3000, (rows // _NEXT_N,), generator=g).tolist()
    contexts[::4] = [contexts[0]] * len(contexts[::4])  # ties
    x = w.make_inputs(contexts, 2, "full")
    n = x["values"].shape[0]
    order = torch.full((n,), -1, dtype=torch.int32, device="cuda")
    block_max = torch.full(
        (n, x["page_table"].shape[1] * 8), float("nan"), device="cuda"
    )
    walk.dsv41_index_walk32_gfx950(
        x["values"],
        x["scales"],
        x["folded"],
        x["cache_2d"],
        x["page_table"],
        x["visible"],
        block_max,
        _NEXT_N,
        order=order,
    )
    capacity = x["page_table"].shape[1] * 64
    key = x["visible"].long().clamp(0, capacity)
    want = torch.sort(key, descending=True, stable=True).indices
    assert order.long().tolist() == want.tolist()
    ref = w.run_walk(x)
    nb = (key + 7) // 8
    for row in range(n):
        assert torch.equal(block_max[row, : nb[row]], ref[row, : nb[row]])


@pytest.mark.parametrize("rows", [1, 7, 16, 17, 255, 256, 257, 540, 960, 3000, 8192])
def test_row_order_is_longest_first(rows):
    """The fused select's row order: visible length descending, equal
    lengths by row (torch's stable sort), with the host's launch constants;
    lengths past the capacity and negative ones rank as clamped."""
    _gpu()
    m = _mod()
    g = torch.Generator(device="cuda").manual_seed(rows)
    visible = torch.randint(
        0, 2000, (rows,), device="cuda", generator=g, dtype=torch.int32
    )
    visible[::5] = 77  # ties
    visible[3::11] = 1999  # ties at the top
    visible[4::13] = 5000  # past the capacity: ranks as 4096
    visible[6::17] = -3  # ranks as 0
    capacity = 4096
    order = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
    m.gluon_dsv41_index_row_order_gfx950[(triton.cdiv(rows, m._ORDER_BLOCK),)](
        visible,
        order,
        rows,
        capacity,
        BLOCK=m._ORDER_BLOCK,
        NUM_WARPS=m._ORDER_WARPS,
        num_warps=m._ORDER_WARPS,
    )
    key = visible.long().clamp(0, capacity)
    want = torch.sort(key, descending=True, stable=True).indices
    assert order.long().tolist() == want.tolist()


def test_caller_route_matches_two_level(monkeypatch):
    """The port forced (TOKENSPEED_DSV41_DECODE_INDEX=1) with its kind floors
    lifted routes run_dsv41_csa2_index_topk (the registered gfx950 path) to
    the two-level path, outputs and slots unchanged in shape; =0, the
    one-level path runs."""
    _gpu()
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    monkeypatch.setattr(indexer_route, "decode_two_level", lambda *args: True)

    w = _walk_tests()
    for ratio, cands, selection in (
        (2, 0, "full"),
        (1, 2048, "full_candidates"),
        (1, 0, "reindex"),
    ):
        x = w.make_inputs(_SMALL, ratio, selection)
        res = {}
        for env in ("0", "1"):
            monkeypatch.setattr(indexer_route, "DECODE_FORCED", env == "1")
            rows = x["values"].shape[0]
            out = (
                torch.empty((rows, 512), dtype=torch.int32, device="cuda"),
                torch.empty((rows,), dtype=torch.int32, device="cuda"),
                torch.empty((rows, cands), dtype=torch.int32, device="cuda"),
                torch.empty((rows,), dtype=torch.int32, device="cuda"),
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
                256,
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
            res[env] = [t.clone() for t in out]
        two = [t.clone() for t in res["1"]]
        out = tuple(torch.empty_like(t) for t in two)
        gi.run_dsv41_csa2_index_topk_two_level(
            x["index_q"],
            x["weights"],
            x["index_cache"],
            x["page_table"],
            x["visible"],
            x["candidate_blocks"],
            512,
            cands,
            8,
            256,
            256,
            None,
            out,
            None,
        )
        for a, b in zip(two, out):
            assert torch.equal(a, b)
        assert torch.equal(res["0"][1], res["1"][1])
        print(selection, "routed == two-level; one-level counts equal")


def _served():
    path = os.environ.get("TOKENSPEED_WALK32_CONTEXTS")
    if not path:
        pytest.skip("TOKENSPEED_WALK32_CONTEXTS not set")
    return json.load(open(path))


@pytest.mark.parametrize("ratio", [2, 1])
def test_served_fused_select_is_exact(ratio):
    _gpu()
    w = _walk_tests()
    x = w.make_inputs(_served(), ratio, "full" if ratio == 2 else "full_candidates")
    print(f"served ratio {ratio}:", check_fused_exact(x, 0 if ratio == 2 else 2048))


@pytest.mark.parametrize("ratio", [2, 1])
def test_served_short_rows_select_exact(ratio):
    """The served step with the short-row path and the walk's row order."""
    _gpu()
    w = _walk_tests()
    x = w.make_inputs(_served(), ratio, "full" if ratio == 2 else "full_candidates")
    stats = check_fused_exact(
        x, 0 if ratio == 2 else 2048, short=16384, walk_order=True
    )
    stats["short_rows"] = int(
        (x["visible"].long() <= (16384 if ratio == 2 else 8192)).sum()
    )
    print(f"served short ratio {ratio}:", stats)
