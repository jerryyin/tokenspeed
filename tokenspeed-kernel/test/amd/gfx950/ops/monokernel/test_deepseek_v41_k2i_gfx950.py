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
"""DeepSeek V4.1 monokernel K2i (``deepseek_v41/k2i.py`` ``k2i_kernel``: an
index source's score and selection in one launch) against TokenSpeed's
regular gfx950 index path, the one ``gluon_dsv41_index_topk_gfx950`` runs
(``run_dsv41_csa2_index_topk`` with ``launch_gfx950_logits``,
``select_rows_gfx950`` and ``select_blocks_gfx950``) on the same packed
queries and MXFP4 index pages:

* the packed query (the ``pack`` stage's E2M1 bytes, UE8M0 words and FP32
  weights against ``_pack_index_q``'s) and the logits bit for bit (every
  column the regular scorer writes: the visible rows up to the last 8-row
  block on a Full row, every candidate column on a Reindex row);
* the selected rows as sets, and then exactly (ids ascending, ``-1``
  padding) with their counts;
* on the candidate source (layer 20) the 2048 candidate blocks likewise.

Layer kinds: Full (layers 2, 8, 14: ratio 2, so 110k / 380k context holds
55,000 / 190,000 index rows), the candidate source (20: ratio 1, 110,000 /
380,000 rows, top 512 and the blocks) and Reindex (24-36: 2048 candidate
blocks a row); 1 (decode), 6 (one request's verify) and 12 rows (two
requests, own tables and lengths). Ties are pinned first: index pages whose
rows repeat a few patterns make most logits equal, so the boundary is a run
of ties and the regular rule (equal logits: the lowest columns) decides.
One scratch serves every launch of a test (a new tag each) and launches of
6 and 12 rows alternate on it. One GPU: the index heads are replicated, so
the launch is the same at TP4 and TP2. Every output starts as garbage."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (  # noqa: E402
    _pack_index_q,
    launch_gfx950_logits,
    run_dsv41_csa2_index_topk,
    run_dsv41_csa2_index_topk_k2i,
    select_blocks_gfx950,
    select_rows_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    k2i,
)

PAGE = 64
ROW_BYTES = 68
CHAIN = 6  # a verify step's tokens a request
CONTEXTS = {"110k": 110_000, "380k": 380_000}


def _cache(rows: int, seed: int, patterns: int | None = None) -> torch.Tensor:
    """``[pages, 64, 68]`` page-planar MXFP4 index rows for ``rows`` rows (a
    page's 64 E2M1 rows, then their 4 UE8M0 scales each), with spare pages.
    ``patterns``: every row repeats one of that many rows (equal logits)."""
    g = torch.Generator().manual_seed(seed)
    pages = -(-rows // PAGE) + 3
    codes = torch.randint(0, 256, (pages * PAGE, 64), generator=g, dtype=torch.uint8)
    scales = torch.randint(119, 125, (pages * PAGE, 4), generator=g).to(torch.uint8)
    if patterns is not None:
        pick = torch.randint(0, patterns, (pages * PAGE,), generator=g)
        codes, scales = codes[pick], scales[pick]
    planes = torch.cat(
        [codes.view(pages, PAGE * 64), scales.view(pages, PAGE * 4)], dim=1
    )
    return planes.view(pages, PAGE, ROW_BYTES).cuda()


def _queries(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(rows, 32, 128, generator=g).bfloat16()
    w = (torch.randn(rows, 32, generator=g) * 0.25).bfloat16()
    return q.cuda(), w.cuda()


def _tables(rows: int, cache: torch.Tensor, context: int, ratio: int, seed: int):
    """Each request's page table (a permutation of the cache's pages, one
    table a request, rows of one request sharing it) and each row's visible
    index rows: request ``i``'s verify chain ends at ``context - 1000 i``."""
    g = torch.Generator().manual_seed(seed)
    pages = cache.shape[0]
    requests = max(1, rows // CHAIN)
    chain = rows // requests
    table = torch.empty(rows, pages - 1, dtype=torch.int32)
    visible = torch.empty(rows, dtype=torch.int32)
    for i in range(requests):
        order = torch.randperm(pages, generator=g)[: pages - 1].int()
        end = context - 1000 * i
        for t in range(chain):
            r = i * chain + t
            table[r] = order
            visible[r] = (end - chain + t + 1) // ratio
    return table.cuda(), visible.cuda()


def _candidates(visible: torch.Tensor, seed: int, short: bool = False):
    """Each row's 2048 candidate blocks: ascending distinct ids among the
    row's visible blocks, ``-1`` padded (``short``: the last row has 100)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.full((visible.shape[0], 2048), -1, dtype=torch.int32)
    for r, v in enumerate(visible.tolist()):
        blocks = (v + 7) // 8
        n = min(2048, blocks)
        if short and r == visible.shape[0] - 1:
            n = min(n, 100)
        out[r, :n] = torch.randperm(blocks, generator=g)[:n].sort().values.int()
    return out.cuda()


def _outputs(rows: int, blocks: int):
    dev = dict(dtype=torch.int32, device="cuda")
    return (
        torch.full((rows, 512), -7, **dev),
        torch.full((rows,), -7, **dev),
        torch.full((rows, blocks), -7, **dev),
        torch.full((rows,), -7, **dev),
    )


def _regular(q, w, cache, table, visible, candidates, blocks):
    out = _outputs(q.shape[0], blocks)
    run_dsv41_csa2_index_topk(
        q,
        w,
        cache,
        table,
        visible,
        candidates,
        512,
        blocks,
        8,
        q.shape[0],
        256,
        None,
        out,
        None,
        launch_logits=launch_gfx950_logits,
        select_rows=select_rows_gfx950,
        select_blocks=select_blocks_gfx950,
    )
    return out


def _regular_logits(q, w, cache, table, visible, candidates):
    packed = _pack_index_q(q, w)
    width = candidates.shape[1] * 8 if candidates is not None else table.shape[1] * PAGE
    logits = torch.full((q.shape[0], width), float("nan"), device="cuda")
    launch_gfx950_logits(
        *packed, cache.flatten(1), table, visible, candidates, logits, 256
    )
    return logits, packed


class _Launcher:
    """K2i launches on one scratch, a new step (tag) each; ``chain``: the
    rows of a request ``_tables`` built (6 from 6 rows), which a Full layer
    scores from one key load, or 1 (each row alone)."""

    chain = None

    def _chain(self, rows):
        if self.chain is not None:
            return self.chain
        return CHAIN if rows % CHAIN == 0 else 1

    def __init__(self):
        self.scratch = torch.zeros(
            k2i.scratch_pairs(), dtype=torch.int64, device="cuda"
        )
        self.step = torch.zeros(1, dtype=torch.int32, device="cuda")

    def select(self, q, w, cache, table, visible, candidates, blocks):
        self.step.add_(1)
        out = _outputs(q.shape[0], blocks)
        run_dsv41_csa2_index_topk_k2i(
            q,
            w,
            cache,
            table,
            visible,
            candidates,
            512,
            blocks,
            8,
            q.shape[0],
            256,
            None,
            out,
            None,
            self.scratch,
            self.step,
            self._chain(q.shape[0]),
        )
        torch.cuda.synchronize()
        return out

    def logits(self, q, w, cache, table, visible, candidates):
        """One K2i launch without blocks: its logits ``[R, width]`` and its
        packed query (the work buffer's E2M1 bytes, UE8M0 words, weights)."""
        self.step.add_(1)
        rows = q.shape[0]
        out = _outputs(rows, 0)
        work = k2i.launch_k2i(
            self.scratch,
            self.step,
            q,
            w,
            cache.flatten(1),
            table,
            visible,
            candidates,
            *out,
            0,
            chain=self._chain(rows),
        )
        torch.cuda.synchronize()
        width = (
            candidates.shape[1] * 8 if candidates is not None else table.shape[1] * PAGE
        )
        slices = k2i.config(rows, width, candidates is not None)["NS"]
        tail = work[k2i.packed_offset(rows, slices, width, 0) :]
        n = rows * 32 * 64 // 4
        packed = (
            tail[:n].view(torch.uint8).view(rows, 32, 64),
            tail[n : n + rows * 32].view(torch.int32).view(rows, 32),
            tail[n + rows * 32 : n + rows * 64].view(rows, 32),
        )
        return work[: rows * width].view(rows, width), packed


def _written(visible, width, candidates):
    """The columns the regular scorer writes, per row (a mask)."""
    cols = torch.arange(width, device="cuda")[None, :]
    if candidates is not None:
        return torch.ones(visible.shape[0], width, dtype=torch.bool, device="cuda")
    end = ((visible.long() + 7) // 8 * 8).clamp(max=width)[:, None]
    return cols < end


def _check_logits(launcher, q, w, cache, table, visible, candidates):
    ref, ref_packed = _regular_logits(q, w, cache, table, visible, candidates)
    got, packed = launcher.logits(q, w, cache, table, visible, candidates)
    # K2i's pack stage writes the regular pack's bytes, words and weights.
    for name, a, b in zip(("values", "scales", "weights"), packed, ref_packed):
        assert torch.equal(a, b), (name, int((a != b).sum()))
    mask = _written(visible, ref.shape[1], candidates)
    a, b = got[mask], ref[mask]
    same = (a == b) | (torch.isinf(a) & torch.isinf(b) & (a.sign() == b.sign()))
    assert bool(same.all()), (int((~same).sum()), a[~same][:8], b[~same][:8])
    # Bit for bit, not just equal values.
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))


def _check_selection(got, ref, rows):
    for r in range(rows):
        n = int(ref[1][r])
        assert int(got[1][r]) == n, (r, int(got[1][r]), n)
        assert set(got[0][r, :n].tolist()) == set(ref[0][r, :n].tolist()), r
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
    if ref[2].shape[1]:
        for r in range(rows):
            n = int(ref[3][r])
            assert int(got[3][r]) == n, (r, int(got[3][r]), n)
            assert set(got[2][r, :n].tolist()) == set(ref[2][r, :n].tolist()), r
        assert torch.equal(got[2], ref[2]) and torch.equal(got[3], ref[3])


def _case(rows, context, ratio, kind, seed, patterns=None, launcher=None):
    launcher = launcher or _Launcher()
    cache = _cache(context // ratio + 64, seed, patterns)
    table, visible = _tables(rows, cache, context, ratio, seed + 1)
    q, w = _queries(rows, seed + 2)
    candidates = (
        _candidates(visible, seed + 3, short=rows > 1) if kind == "reindex" else None
    )
    blocks = min(2048, table.shape[1] * 8) if kind == "source" else 0
    _check_logits(launcher, q, w, cache, table, visible, candidates)
    ref = _regular(q, w, cache, table, visible, candidates, blocks)
    got = launcher.select(q, w, cache, table, visible, candidates, blocks)
    _check_selection(got, ref, rows)


@pytest.mark.parametrize("patterns", [1, 3])
@pytest.mark.parametrize("rows", [1, 6])
def test_k2i_ties_take_the_lowest_columns(rows, patterns):
    """Ties pinned first: every logit equal (one pattern) or three values
    (the 512th pick inside a run of thousands of equal logits)."""
    _case(rows, 20_000, 2, "full", 500 + rows + patterns, patterns=patterns)
    _case(rows, 20_000, 1, "source", 600 + rows + patterns, patterns=patterns)
    _case(rows, 20_000, 1, "reindex", 700 + rows + patterns, patterns=patterns)


@pytest.mark.parametrize("context", sorted(CONTEXTS))
@pytest.mark.parametrize("rows", [1, 6, 12])
def test_k2i_equals_regular_full(rows, context):
    """Layers 2, 8, 14 (ratio 2)."""
    _case(rows, CONTEXTS[context], 2, "full", 10 * rows + len(context))


@pytest.mark.parametrize("context", sorted(CONTEXTS))
@pytest.mark.parametrize("rows", [1, 6, 12])
def test_k2i_equals_regular_candidate_source(rows, context):
    """Layer 20 (ratio 1): the top 512 and the 2048 candidate blocks."""
    _case(rows, CONTEXTS[context], 1, "source", 20 * rows + len(context))


@pytest.mark.parametrize("rows", [1, 6, 12])
def test_k2i_equals_regular_reindex(rows):
    """Layers 24-36: 2048 candidate blocks a row (the last row's short)."""
    _case(rows, CONTEXTS["110k"], 1, "reindex", 30 * rows)


def test_k2i_short_history_selects_everything():
    """Fewer visible rows than 512: every row is picked, the rest -1."""
    _case(6, 600, 2, "full", 41)
    _case(6, 600, 1, "source", 42)


@pytest.mark.parametrize("rows", [6, 12])
def test_k2i_rows_scored_alone_equal_regular(rows):
    """``chain`` 1: every row's keys loaded for it alone (a decode step of
    ``rows`` requests is scored so); the same bits and selections."""
    launcher = _Launcher()
    launcher.chain = 1
    _case(rows, CONTEXTS["110k"], 2, "full", 60 + rows, launcher=launcher)
    _case(rows, CONTEXTS["110k"], 1, "source", 70 + rows, launcher=launcher)


def test_k2i_alternating_rows_share_scratch():
    launcher = _Launcher()
    for i, rows in enumerate((6, 12, 6, 12)):
        _case(rows, 40_000, 2, "full", 900 + i, launcher=launcher)
        _case(rows, 40_000, 1, "source", 910 + i, launcher=launcher)
