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

"""The gfx950 walk32 block-maxima walk and the two-level CSA2 selection.

Block maxima are checked against an FP64 reference of the same arithmetic
(exact E2M1 x E8M0 products, relu, head weights, head sum): the kernel sums
128 products per head in the MFMA's FP32 accumulator and 32 weighted heads in
FP32, so it may differ from the reference by the rounding of those sums,
bounded here by 2**-17 (about 32 FP32 ulps) of the block's largest
sum_h |w_h| relu(q_h . k). The two-level selection must pick the same rows
as the one-level path, except rows whose logits tie with the row's 512th
logit within that bound (both paths may then pick any of the tied rows).

``TOKENSPEED_WALK32_CONTEXTS`` (a JSON list of per-request contexts) adds the
same checks at that shape (the served decode step: 90 requests x 6 rows).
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
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_REL_TOL = 2.0**-17


def _walk32():
    return pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32"
    )


# ----------------------------------------------------------------- compile (no GPU)


@pytest.mark.parametrize("rows", [6, 3])
@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("short,order", [(0, 0), (16384, 16)])
def test_walk32_compiles_without_spills(pin, rows, short, order):
    walk = _walk32()
    fn = walk.gluon_dsv41_index_walk32_gfx950
    constants = {
        "NN": _NEXT_N,
        "ROWS": rows,
        "NUM_WARPS": 2,
        "PIN_NEWEST": pin,
        "SEG_FIXED": 0,
        "SHORT": short,
        "ORDER_BLOCK": order,
    }
    pointers = {
        "q": "*u8",
        "q_scales": "*u8",
        "weights": "*fp32",
        "index_k_cache": "*u8",
        "visible": "*i32",
        "page_table": "*i32",
        "block_max": "*fp32",
        "tokens": "*fp32",
        "order": "*i32",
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
        options={
            "num_warps": 2,
            "enable_fp_fusion": os.environ.get("WALK32_FMA") == "1",
        },
    )
    asm = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert re.search(r"\.vgpr_spill_count:\s+0\b", asm)
    assert re.search(r"; ScratchSize: 0\b", asm)
    vgprs = int(re.search(r"; NumVgprs: (\d+)", asm).group(1))
    occupancy = int(re.search(r"; Occupancy: (\d+)", asm).group(1))
    print(
        f"walk32 rows={rows} pin={pin} short={short} order={order}: {vgprs} VGPRs, "
        f"occupancy {occupancy}"
    )
    if os.environ.get("WALK32_ASM_DIR"):
        name = f"walk32-rows{rows}-pin{int(pin)}-short{short}-order{order}.s"
        with open(os.path.join(os.environ["WALK32_ASM_DIR"], name), "w") as f:
            f.write(asm)


@pytest.mark.parametrize("staged", [False, True])
def test_cand32_compiles_without_spills(staged):
    walk = _walk32()
    fn = walk.gluon_dsv41_index_cand32_gfx950
    constants = {"SEG_BLOCKS": 128, "NUM_WARPS": 2, "STAGED": staged}
    pointers = {
        "q": "*u8",
        "q_scales": "*u8",
        "weights": "*fp32",
        "index_k_cache": "*u8",
        "visible": "*i32",
        "page_table": "*i32",
        "candidates": "*i32",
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
        options={
            "num_warps": 2,
            "enable_fp_fusion": os.environ.get("WALK32_FMA") == "1",
        },
    )
    asm = compiled.asm["amdgcn"]
    assert "v_mfma_scale_f32_32x32x64_f8f6f4" in asm
    assert re.search(r"\.vgpr_spill_count:\s+0\b", asm)
    vgprs = int(re.search(r"; NumVgprs: (\d+)", asm).group(1))
    occupancy = int(re.search(r"; Occupancy: (\d+)", asm).group(1))
    print(f"cand32 staged={staged}: {vgprs} VGPRs, occupancy {occupancy}")
    if os.environ.get("WALK32_ASM_DIR"):
        with open(
            os.path.join(os.environ["WALK32_ASM_DIR"], f"cand32-staged{int(staged)}.s"),
            "w",
        ) as f:
            f.write(asm)


# ----------------------------------------------------------------- GPU checks


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx950" not in arch:
        pytest.skip("gfx950 only")


def make_inputs(contexts, ratio, selection="full", seed=7101):
    """The suite's inputs (generators.dsv41.index_topk_inputs) for ``contexts``
    at ``ratio``, packed as the gfx950 scorers read them."""
    from tokenspeed_kernel.benchmark.generators import dsv41 as gen
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    config = gen._DSV41Config("dsv41_flash_tp4", 64, 128, 512, 32, 8, 2048)
    table_pages = 8192 if ratio == 2 else 16384
    need = max(c // ratio for c in contexts)
    table_pages = max(table_pages if need > 4096 else 64, -(-need // 64))
    x = gen.index_topk_inputs(
        config, list(contexts), _NEXT_N, ratio, selection, table_pages, seed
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


def reference_block_maxima(x):
    """FP64 block maxima [rows, blocks] and the bound S (the block's largest
    sum_h |w_h| relu(q_h . k)) of every row of ``make_inputs``' tensors."""
    values, scales, folded = x["values"], x["scales"], x["folded"]
    cache, table, visible = x["cache_2d"], x["page_table"], x["visible"]
    rows = values.shape[0]
    q = _decode(values, scales.view(torch.uint8).reshape(rows, 32, 4))
    w = folded.to(torch.float64)
    blocks = table.shape[1] * 8
    ref = torch.full((rows, blocks), -torch.inf, dtype=torch.float64, device=q.device)
    bound = torch.zeros((rows, blocks), dtype=torch.float64, device=q.device)
    vis = visible.tolist()
    for first in range(0, rows, _NEXT_N):
        rr = slice(first, first + _NEXT_N)
        end = max(vis[rr])
        pages = table[first, : -(-end // 64)].long()
        for p0 in range(0, pages.numel(), 512):
            pg = pages[p0 : p0 + 512]
            data = cache[pg]
            codes = data[:, : 64 * 64].reshape(-1, 64)
            sf = data[:, 64 * 64 : 64 * 68].reshape(-1, 4)
            k = _decode(codes, sf)
            dots = torch.einsum("rhd,nd->rhn", q[rr], k).clamp_min(0)
            terms = dots * w[rr, :, None]
            logit = terms.sum(1)
            mag = (dots * w[rr, :, None].abs()).sum(1)
            col = p0 * 64 + torch.arange(logit.shape[1], device=q.device)
            live = col[None, :] < visible[rr, None]
            logit = torch.where(live, logit, -torch.inf)
            mag = torch.where(live, mag, 0)
            b0 = p0 * 8
            nb = logit.shape[1] // 8
            ref[rr, b0 : b0 + nb] = logit.reshape(logit.shape[0], nb, 8).amax(-1)
            bound[rr, b0 : b0 + nb] = mag.reshape(mag.shape[0], nb, 8).amax(-1)
    return ref, bound


def run_walk(x, pin=False, segments=None, seg_tiles=0):
    walk = _walk32()
    rows = x["values"].shape[0]
    out = torch.full((rows, x["page_table"].shape[1] * 8), float("nan"), device="cuda")
    walk.dsv41_index_walk32_gfx950(
        x["values"],
        x["scales"],
        x["folded"],
        x["cache_2d"],
        x["page_table"],
        x["visible"],
        out,
        _NEXT_N,
        pin_newest=pin,
        segments=segments,
        seg_tiles=seg_tiles,
    )
    return out


def check_block_maxima(x, got):
    """Assert the walk's maxima match the FP64 reference within the bound;
    return (blocks compared, max |error| / S, blocks bit-equal to the FP32
    rounding of the reference)."""
    ref, bound = reference_block_maxima(x)
    nblocks = ((x["visible"].long() + 7) // 8).tolist()
    total = equal = 0
    worst = 0.0
    for row, nb in enumerate(nblocks):
        g = got[row, :nb].double()
        r = ref[row, :nb]
        s = bound[row, :nb]
        both_inf = torch.isinf(g) & torch.isinf(r) & (g == r)
        err = torch.where(both_inf, 0.0, (g - r).abs())
        assert not torch.isnan(err).any(), f"row {row}: unwritten or NaN block"
        lim = _REL_TOL * s + 1e-30
        assert bool(
            (err <= lim).all()
        ), f"row {row}: block maxima off by {float((err / (s + 1e-30)).max())} of S"
        worst = max(worst, float((err / (s + 1e-30)).max()))
        equal += int((g == r.float().double()).sum())
        total += nb
    return total, worst, equal


def one_and_two_level(x, candidates):
    """Row ids of the one-level path and of the two-level prototype."""
    from tokenspeed_kernel.ops.attention.dsv41 import gluon as gb  # noqa: F401
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    rows = x["values"].shape[0]
    res = []
    for fn in ("one", "two"):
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
            x["candidate_blocks"],
            512,
            candidates,
            8,
            256,
            256,
            None,
            out,
            None,
        )
        if fn == "one":
            gi.run_dsv41_csa2_index_topk(
                *args,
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
        else:
            gi.run_dsv41_csa2_index_topk_two_level(*args, next_n=_NEXT_N)
        res.append([t.clone() for t in out])
    return res


def check_topk(x, candidates=0):
    """Compare the two paths' 512 rows (and the source's candidate blocks) per
    row; differences must be boundary ties within the bound. Returns counts."""
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

    (one, one_n, one_b, one_bn), (two, two_n, two_b, two_bn) = one_and_two_level(
        x, candidates
    )
    rows = one.shape[0]
    width = x["page_table"].shape[1] * 64
    cand = x["candidate_blocks"]
    cols = width if cand is None else cand.shape[1] * 8
    scored = torch.empty((rows, cols), dtype=torch.float32, device="cuda")
    gi.launch_gfx950_logits(
        x["values"],
        x["scales"],
        x["folded"],
        x["cache_2d"],
        x["page_table"],
        x["visible"],
        None if cand is None else cand.to(torch.int32).contiguous(),
        scored,
        256,
        None,
    )
    col = torch.arange(width, device="cuda")
    if cand is None:
        logits = scored
    else:
        # Candidate columns back to logical rows (-inf where none).
        logits = torch.full((rows, width), -torch.inf, device="cuda")
        c = torch.arange(cols, device="cuda")
        logical = cand.long()[:, c // 8] * 8 + c % 8
        ok = (cand.long()[:, c // 8] >= 0) & (logical < width)
        r = torch.arange(rows, device="cuda")[:, None].expand_as(logical)
        logits[r[ok], logical[ok]] = scored[ok]
    stats = {"rows": rows, "rows_equal": 0, "rows_tie": 0, "keys_swapped": 0}
    assert torch.equal(one_n, two_n)
    for row in range(rows):
        a = set(one[row, : int(one_n[row])].tolist())
        b = set(two[row, : int(two_n[row])].tolist())
        if a == b:
            stats["rows_equal"] += 1
            continue
        live = int((logits[row] > -torch.inf).sum())
        kth = logits[row].topk(max(1, min(512, live))).values[-1]
        diff = torch.tensor(sorted(a ^ b), device="cuda")
        gap = (logits[row, diff] - kth).abs().double()
        scale = logits[row, diff].abs().double().max() + kth.abs().double()
        assert bool(
            (gap <= _REL_TOL * scale + 1e-30).all()
        ), f"row {row}: {len(a ^ b) // 2} rows differ, not boundary ties"
        stats["rows_tie"] += 1
        stats["keys_swapped"] += len(a - b)
    if candidates:
        stats["candidate_rows_equal"] = 0
        for row in range(rows):
            a = set(one_b[row, : int(one_bn[row])].tolist())
            b = set(two_b[row, : int(two_bn[row])].tolist())
            stats["candidate_rows_equal"] += int(a == b)
    return stats


_SMALL = [70, 700, 4100, 9000, 20000, 33333]


def reference_candidate_logits(x):
    """FP64 logits [rows, 8 * blocks] of the candidate columns and the bound S
    (sum_h |w_h| relu(q_h . k)) of each, -inf / 0 where a column maps to no
    visible row."""
    values, scales, folded = x["values"], x["scales"], x["folded"]
    cache, table, visible = x["cache_2d"], x["page_table"], x["visible"]
    cand = x["candidate_blocks"].long()
    rows, cols = values.shape[0], cand.shape[1] * 8
    q = _decode(values, scales.view(torch.uint8).reshape(rows, 32, 4))
    w = folded.to(torch.float64)
    c = torch.arange(cols, device=q.device)
    ref = torch.full((rows, cols), -torch.inf, dtype=torch.float64, device=q.device)
    bound = torch.zeros((rows, cols), dtype=torch.float64, device=q.device)
    for row in range(rows):
        block = cand[row, c // 8]
        logical = block * 8 + c % 8
        ok = (block >= 0) & (logical < int(visible[row]))
        lg = logical[ok]
        page = table[row, lg // 64].long()
        data = cache[page]
        codes = data[
            torch.arange(lg.numel(), device=q.device)[:, None],
            (lg % 64)[:, None] * 64 + torch.arange(64, device=q.device),
        ]
        sf = data[
            torch.arange(lg.numel(), device=q.device)[:, None],
            64 * 64 + (lg % 64)[:, None] * 4 + torch.arange(4, device=q.device),
        ]
        k = _decode(codes, sf)
        dots = (q[row] @ k.T).clamp_min(0)
        ref[row, ok] = (dots * w[row, :, None]).sum(0)
        bound[row, ok] = (dots * w[row, :, None].abs()).sum(0)
    return ref, bound


def check_candidate_logits(x):
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32 import (
        dsv41_index_cand32_gfx950,
    )

    cand = x["candidate_blocks"].to(torch.int32).contiguous()
    got = torch.full((cand.shape[0], cand.shape[1] * 8), float("nan"), device="cuda")
    dsv41_index_cand32_gfx950(
        x["values"],
        x["scales"],
        x["folded"],
        x["cache_2d"],
        x["page_table"],
        x["visible"],
        cand,
        got,
    )
    ref, bound = reference_candidate_logits(x)
    g = got.double()
    both_inf = torch.isinf(g) & torch.isinf(ref) & (g == ref)
    err = torch.where(both_inf, 0.0, (g - ref).abs())
    assert not torch.isnan(err).any(), "unwritten or NaN logit"
    assert bool((err <= _REL_TOL * bound + 1e-30).all()), "candidate logits off"
    live = ~torch.isinf(ref)
    worst = float((err[live] / (bound[live] + 1e-30)).max()) if live.any() else 0.0
    equal = int((g[live] == ref[live].float().double()).sum())
    return int(live.sum()), worst, equal


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("rows", ["6", "3"])
def test_walk32_block_maxima_match_reference(ratio, pin, rows, monkeypatch):
    _gpu()
    monkeypatch.setenv("TOKENSPEED_WALK32_ROWS", rows)
    x = make_inputs(_SMALL, ratio)
    got = run_walk(x, pin=pin)
    if pin:
        newest = ((x["visible"].long() - 1) // 8).clamp_min(0)
        row = torch.arange(got.shape[0], device="cuda")
        assert bool(torch.isinf(got[row, newest]).all())
        got[row, newest] = float("nan")
        ref, _ = reference_block_maxima(x)
        got[row, newest] = ref[row, newest].float()
    total, worst, equal = check_block_maxima(x, got)
    print(f"ratio {ratio}: {total} blocks, max err/S {worst:.3g}, {equal} bit-equal")


_KINDS = {
    "dense": (2, 0, "full"),
    "source": (1, 2048, "full_candidates"),
    "consumer": (1, 0, "reindex"),
}


@pytest.mark.parametrize("kind", list(_KINDS))
def test_two_level_selects_one_level_rows(kind):
    _gpu()
    ratio, candidates, selection = _KINDS[kind]
    x = make_inputs(_SMALL, ratio, selection)
    print(kind, check_topk(x, candidates))


@pytest.mark.parametrize("ratio", [1, 2])
def test_walk32_fixed_segments_match_even_split(ratio):
    """seg_tiles (fixed 64-page segments, the prefill windows' walk) splits the
    work differently but scores every block in one workgroup either way: the
    block maxima are bit-identical to the even split's."""
    _gpu()
    x = make_inputs(_SMALL, ratio)
    even = run_walk(x)
    fixed = run_walk(x, seg_tiles=64)
    nblocks = ((x["visible"].long() + 7) // 8).tolist()
    for row, nb in enumerate(nblocks):
        assert torch.equal(even[row, :nb], fixed[row, :nb]), f"row {row}"


def test_cand32_logits_match_reference():
    _gpu()
    x = make_inputs(_SMALL, 1, "reindex")
    total, worst, equal = check_candidate_logits(x)
    print(f"cand32: {total} logits, max err/S {worst:.3g}, {equal} bit-equal")


def _cand32_staged_equal(x, monkeypatch):
    """cand32 with TOKENSPEED_CAND32_STAGED=1 and =0: bit-identical logits
    (NaN-initialised outputs, so every written column is compared)."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer_walk32 import (
        dsv41_index_cand32_gfx950,
    )

    cand = x["candidate_blocks"].to(torch.int32).contiguous()
    outs = []
    for staged in ("1", "0"):
        monkeypatch.setenv("TOKENSPEED_CAND32_STAGED", staged)
        got = torch.full(
            (cand.shape[0], cand.shape[1] * 8), float("nan"), device="cuda"
        )
        dsv41_index_cand32_gfx950(
            x["values"],
            x["scales"],
            x["folded"],
            x["cache_2d"],
            x["page_table"],
            x["visible"],
            cand,
            got,
        )
        outs.append(got)
    assert not outs[0].isnan().any()
    assert torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32))
    return outs[0].numel()


def test_cand32_staged_equals_unstaged(monkeypatch):
    """The staged candidate lookups give the per-tile lookups' logits bit for
    bit, also with padded (-1), past-visible, unordered and repeated blocks."""
    _gpu()
    x = make_inputs(_SMALL, 1, "reindex")
    n = _cand32_staged_equal(x, monkeypatch)
    cand = x["candidate_blocks"].clone()
    g = torch.Generator(device="cuda").manual_seed(5)
    cand[:, 3::7] = -1
    cand[:, 5::11] = cand[:, 5::11] + 100000  # past every row's visible keys
    cand[1::2] = cand[1::2].flip(1)
    cand[:, 9::13] = cand[:, 2:3]
    perm = torch.randperm(cand.shape[1], device="cuda", generator=g)
    cand[::3] = cand[::3][:, perm]
    x["candidate_blocks"] = cand.contiguous()
    n += _cand32_staged_equal(x, monkeypatch)
    print(f"cand32 staged == unstaged: {n} logits")


def _served():
    path = os.environ.get("TOKENSPEED_WALK32_CONTEXTS")
    if not path:
        pytest.skip("TOKENSPEED_WALK32_CONTEXTS not set")
    return json.load(open(path))


@pytest.mark.parametrize("ratio", [2, 1])
def test_served_block_maxima(ratio):
    _gpu()
    x = make_inputs(_served(), ratio)
    total, worst, equal = check_block_maxima(x, run_walk(x))
    print(
        f"served ratio {ratio}: {total} blocks, max err/S {worst:.3g}, {equal} bit-equal"
    )


@pytest.mark.parametrize("kind", list(_KINDS))
def test_served_two_level(kind):
    _gpu()
    ratio, candidates, selection = _KINDS[kind]
    x = make_inputs(_served(), ratio, selection)
    print(f"served {kind}: {check_topk(x, candidates)}")


def test_served_cand32_logits(monkeypatch):
    _gpu()
    x = make_inputs(_served(), 1, "reindex")
    total, worst, equal = check_candidate_logits(x)
    print(f"served cand32: {total} logits, max err/S {worst:.3g}, {equal} bit-equal")
    n = _cand32_staged_equal(x, monkeypatch)
    print(f"served cand32 staged == unstaged: {n} logits")
