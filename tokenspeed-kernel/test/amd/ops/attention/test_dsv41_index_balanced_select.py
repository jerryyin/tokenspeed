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

"""The gfx950 CSA2 row selector's balanced slices, without a GPU.

``TOKENSPEED_DSV41_INDEX_BALANCED_SELECT`` changes only how many column
slices the split select cuts a Full tile's own-history rows (decode and
verify rows, each reading its request's history) into. These tests check the
switch, the slice counts at the DEP8 Mix round's tile shapes, which calls the
driver marks as own-history, and, on a torch model of the split select's
contract (each row's live width cut into ``slices`` 256-column-aligned
slices, every slice's top ``take`` under the selector's order, a merge of the
survivors), that the balanced slice counts keep the one-launch ids, order,
boundary ties and lengths. The kernels themselves run in
``test_gluon_dsv41_index_select_balanced.py`` (GPU only).
"""

import math

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as driver

gfx950 = pytest.importorskip("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer")

# Page-table capacity in logits columns: ratio 2 and ratio 1 decode tables
# (1,048,576 tokens), and Reindex's 2,048 candidate blocks.
RATIO2 = 8192 * 64
RATIO1 = 16384 * 64
REINDEX = 2048 * 8


@pytest.fixture
def balanced():
    with gfx950.use_balanced_select(True):
        yield


def test_switch_is_off_by_default_and_read_from_the_environment(monkeypatch):
    assert gfx950._BALANCED_SELECT_ENV == "TOKENSPEED_DSV41_INDEX_BALANCED_SELECT"
    monkeypatch.delenv(gfx950._BALANCED_SELECT_ENV, raising=False)
    assert gfx950._env_switch(gfx950._BALANCED_SELECT_ENV) is False
    for value, expected in (("0", False), ("1", True), ("true", False)):
        monkeypatch.setenv(gfx950._BALANCED_SELECT_ENV, value)
        assert gfx950._env_switch(gfx950._BALANCED_SELECT_ENV) is expected


def test_use_balanced_select_restores_the_default():
    before = gfx950.balanced_select_enabled_gfx950()
    with gfx950.use_balanced_select(True):
        assert gfx950.balanced_select_enabled_gfx950() is True
        with gfx950.use_balanced_select(False):
            assert gfx950.balanced_select_enabled_gfx950() is False
        assert gfx950.balanced_select_enabled_gfx950() is True
    assert gfx950.balanced_select_enabled_gfx950() is before
    with pytest.raises(RuntimeError):
        with gfx950.use_balanced_select(True):
            raise RuntimeError("inside")
    assert gfx950.balanced_select_enabled_gfx950() is before


@pytest.mark.parametrize(
    ("queries", "width", "expected"),
    [
        # A Mix round's decode tiles at 95 requests (570 rows: 256, 256, 58)
        # and the busiest rank's 117 (702 rows: 256, 256, 190).
        (256, RATIO2, 4),
        (190, RATIO2, 6),
        (58, RATIO2, 16),
        (256, RATIO1, 4),
        (128, RATIO2, 8),
        (1, RATIO2, 16),
        # Narrow capacities keep at least 8,192 columns a slice.
        (256, REINDEX, 2),
        (256, 4096, 1),
        (0, RATIO2, 1),
    ],
)
def test_balanced_slices_at_mix_shapes(queries, width, expected):
    assert gfx950.balanced_select_slices_gfx950(queries, width) == expected


@pytest.mark.parametrize("queries", [1, 2, 7, 16, 58, 64, 100, 128, 190, 255, 256])
@pytest.mark.parametrize("width", [512, 4096, 8192, REINDEX, 100_000, RATIO2, RATIO1])
def test_balanced_slices_never_fewer_than_the_split_rule(queries, width):
    balanced = gfx950.balanced_select_slices_gfx950(queries, width)
    split = gfx950.split_select_slices_gfx950(queries, width)
    assert split <= balanced <= gfx950._SPLIT_MAX_SLICES
    assert balanced <= max(1, math.ceil(width / gfx950._SPLIT_MIN_COLS))
    assert queries * balanced <= max(
        gfx950._BALANCED_TARGET_CTAS + queries, queries * split
    )


def test_split_slices_take_the_balanced_count_only_when_asked():
    q, w = 256, RATIO2
    split = gfx950.split_select_slices_gfx950(q, w)
    with gfx950.use_balanced_select(False):
        for own, limited in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            assert gfx950.split_slices_gfx950(q, w, own, limited) == split
    with gfx950.use_balanced_select(True):
        assert gfx950.split_slices_gfx950(q, w, True, True) == 4
        assert gfx950.split_slices_gfx950(q, w, True, False) == split
        assert gfx950.split_slices_gfx950(q, w, False, True) == split
        assert gfx950.split_slices_gfx950(q, w) == split


# ---------------------------------------------------------------- the driver


class _Recorder:
    """A selector with the gfx950 attribute that records its keyword args and
    selects exactly with the torch model."""

    balances_own_history = True

    def __init__(self):
        self.calls = []

    def __call__(self, logits, candidates, live, topk, row_out, row_lens, **kw):
        self.calls.append(
            {"rows": logits.shape[0], "candidates": candidates is not None, **kw}
        )
        if candidates is not None:
            row_out.fill_(-1)
            row_lens.zero_()
            return
        _model_select(logits, candidates, live, topk, row_out, row_lens, slices=1)


def _plain_selector(calls):
    def select(logits, candidates, live, topk, row_out, row_lens):
        calls.append(logits.shape[0])
        _model_select(logits, candidates, live, topk, row_out, row_lens, slices=1)

    return select


def _fake_pack(monkeypatch):
    # The pack is a Triton launch; the fake keeps each row's global index.
    def pack(q, w, zero=None):
        tokens = q.shape[0]
        values = torch.zeros((tokens, 32, 64), dtype=torch.uint8)
        index = torch.arange(tokens, dtype=torch.int32)
        scales = index[:, None].expand(tokens, 32).contiguous()
        if zero is not None:
            zero.zero_()
        return values, scales, torch.zeros((tokens, 32), dtype=torch.float32)

    monkeypatch.setattr(driver, "_pack_index_q", pack)

    # The contract check wants device tensors; allocate the four outputs.
    def outputs(index_q, *args):
        topk, candidate_topk = args[5], args[6]
        tokens = index_q.shape[0]
        return tuple(
            torch.empty(shape, dtype=torch.int32)
            for shape in (
                (tokens, topk),
                (tokens,),
                (tokens, candidate_topk),
                (tokens,),
            )
        )

    monkeypatch.setattr(driver, "_index_topk_outputs", outputs)


def _fake_logits(scores):
    # Row r of a tile is global query scales[r, 0]; its visible columns take
    # that query's scores, the rest of its block-rounded width -inf.
    def launch(values, scales, w, cache_2d, table, visible, candidates, logits, chunk):
        rows = scales[:, 0].long()
        logits.fill_(-torch.inf)
        width = logits.shape[1]
        for i, q in enumerate(rows.tolist()):
            live = min(int(visible[i]), width)
            logits[i, :live] = scores[q, :live]

    return launch


def _call_driver(table, visible, scores, select_rows, candidates=None, chunk=256):
    tokens = table.shape[0]
    q = torch.zeros((tokens, 32, 128), dtype=torch.bfloat16)
    weights = torch.zeros((tokens, 32), dtype=torch.float32)
    cache = torch.zeros((int(table.max()) + 2, 64, 68), dtype=torch.uint8)
    return driver.run_dsv41_csa2_index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        candidates,
        512,
        0,
        8,
        chunk,
        256,
        None,
        None,
        None,
        launch_logits=_fake_logits(scores),
        select_rows=select_rows,
        select_blocks=None,
    )


def _decode_rows(requests, rows_per_request, pages, widths):
    table = torch.arange(1, pages + 1, dtype=torch.int32)[None, :].repeat(
        requests * rows_per_request, 1
    )
    visible = torch.tensor(widths, dtype=torch.int32).repeat_interleave(
        rows_per_request
    )
    return table.contiguous(), visible


def test_driver_marks_decode_tiles_as_own_history(monkeypatch):
    _fake_pack(monkeypatch)
    widths = [3000, 700, 64 * 40, 129, 5000, 1, 0, 2048, 4096, 640, 333]
    table, visible = _decode_rows(len(widths), 6, 80, widths)
    scores = torch.randn(table.shape[0], 80 * 64).round()
    select = _Recorder()
    rows, lens, _, _ = _call_driver(table, visible, scores, select, chunk=32)
    assert [c["rows"] for c in select.calls] == [32, 32, 2]
    assert all(c.get("own_history") is True for c in select.calls)
    # The hint changes no id: compare with the model over whole rows.
    ref_rows = torch.empty_like(rows)
    ref_lens = torch.empty_like(lens)
    logits = torch.full_like(scores, -torch.inf)
    for i in range(scores.shape[0]):
        logits[i, : int(visible[i])] = scores[i, : int(visible[i])]
    _model_select(logits, None, visible, 512, ref_rows, ref_lens, slices=1)
    assert torch.equal(rows, ref_rows) and torch.equal(lens, ref_lens)


def test_driver_leaves_prefill_windows_and_candidates_unmarked(monkeypatch):
    _fake_pack(monkeypatch)
    pages = 40
    # A prefill window: one request's table row broadcast over its queries.
    tokens = 300
    table = torch.arange(1, pages + 1, dtype=torch.int32)[None, :].expand(tokens, -1)
    visible = torch.arange(pages * 64 - tokens, pages * 64, dtype=torch.int32)
    scores = torch.randn(tokens, pages * 64)
    select = _Recorder()
    _call_driver(table, visible, scores, select)
    assert [c["rows"] for c in select.calls] == [256, 44]
    assert all("own_history" not in c for c in select.calls)
    # Reindex: candidate columns, never marked.
    table, visible = _decode_rows(4, 6, pages, [2000, 900, 2559, 64])
    candidates = torch.arange(64, dtype=torch.int32)[None, :].repeat(24, 1)
    select = _Recorder()
    _call_driver(table, visible, torch.randn(24, 512), select, candidates=candidates)
    assert select.calls and all("own_history" not in c for c in select.calls)


def test_driver_passes_no_hint_to_a_selector_without_the_attribute(monkeypatch):
    _fake_pack(monkeypatch)
    table, visible = _decode_rows(3, 6, 20, [1000, 50, 1280])
    calls = []
    _call_driver(table, visible, torch.randn(18, 1280), _plain_selector(calls))
    assert calls == [18]


def test_gfx950_selector_forwards_the_hint(monkeypatch):
    package = pytest.importorskip("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41")
    seen = []

    def launcher(logits, candidates, live, topk, row_out, row_lens, **kw):
        seen.append(kw)

    monkeypatch.setattr(
        package, "launch_gluon_dsv41_index_topk_select_split_gfx950", launcher
    )
    assert driver.select_rows_gfx950.balances_own_history is True
    args = (torch.zeros(2, 8), None, None, 4, torch.zeros(2, 4), torch.zeros(2))
    driver.select_rows_gfx950(*args)
    driver.select_rows_gfx950(*args, own_history=True)
    assert seen == [{"own_history": False}, {"own_history": True}]


# ------------------------------------------- the split select's contract, model


def _order_keys(values):
    # The selector's monotone FP32 -> uint32 order (as int64): -0.0 < +0.0.
    bits = values.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >= 1 << 31, bits ^ 0xFFFFFFFF, bits ^ (1 << 31))


def _top(values, columns, take):
    """Positions of the top ``take`` live entries (``columns`` ascending):
    larger order key first, then the lower column; NaN and -inf are not
    live."""
    live = torch.nonzero(values > -torch.inf).flatten()
    # A stable sort of column-ordered entries keeps the lower column first
    # among equal keys.
    order = torch.sort(_order_keys(values[live]), descending=True, stable=True)
    return live[order.indices[:take]]


def _model_select(logits, candidates, live_widths, topk, row_out, row_lens, slices):
    """The split select's contract on CPU: ``slices`` 1 is the one-launch
    select. Each row's live width (or the capacity) is cut into ``slices``
    slices of a multiple of 256 columns; a slice keeps its top ``take``
    (column ordered); the merge keeps the row's top ``take`` of the
    survivors, ordered by order key, then column."""
    assert candidates is None
    queries, width = logits.shape
    take = min(int(topk), width)
    for q in range(queries):
        row_width = width
        if live_widths is not None:
            row_width = min(width, max(int(live_widths[q]), 0))
        slice_cols = (
            math.ceil(math.ceil(row_width / slices) / 256) * 256 if row_width else 256
        )
        survivors = []
        for s in range(slices):
            begin = s * slice_cols
            end = min(begin + slice_cols, row_width)
            if begin >= end:
                continue
            values = logits[q, begin:end]
            picked = _top(values, None, take).sort().values
            survivors.append((picked + begin, values[picked]))
        # Survivors are slice-major and column ordered, so column ordered.
        columns = torch.cat([c for c, _ in survivors] or [torch.empty(0).long()])
        values = torch.cat([v for _, v in survivors] or [torch.empty(0)])
        picked = columns[_top(values, columns, take)].sort().values
        row_out[q].fill_(-1)
        row_out[q, : picked.numel()] = picked.to(row_out.dtype)
        row_lens[q] = picked.numel()


def _scores(kind, rows, width, generator):
    if kind == "randn":
        return torch.randn(rows, width, generator=generator)
    if kind == "ties":
        return (torch.randn(rows, width, generator=generator) * 2).round()
    if kind == "equal":
        return torch.full((rows, width), 0.25)
    if kind == "recent":
        # The best scores in each row's newest columns (decode recency), with
        # equal values across the slice boundaries.
        x = torch.randn(rows, width, generator=generator) - 4
        x[:, width // 2 :: 3] = 2.0
        return x
    if kind == "specials":
        x = torch.zeros(rows, width)
        pick = torch.rand(rows, width, generator=generator)
        x = torch.where(pick < 0.3, torch.full_like(x, -0.0), x)
        x = torch.where(pick > 0.999, torch.full_like(x, torch.inf), x)
        x = torch.where((pick > 0.5) & (pick < 0.501), torch.nan, x)
        x = torch.where((pick > 0.7) & (pick < 0.71), -torch.inf, x)
        return x
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["randn", "ties", "equal", "recent", "specials"])
@pytest.mark.parametrize(("queries", "capacity"), [(58, 6000), (12, 9000), (3, 2600)])
def test_balanced_slices_keep_the_one_launch_selection(kind, queries, capacity):
    """Rows of unequal live widths (1 to the capacity, and zero), cut into the
    balanced slice count (at most 16) and into counts on both sides of it,
    select the one-launch ids, order, boundary ties and lengths."""
    generator = torch.Generator().manual_seed(len(kind) * 1000 + queries)
    logits = _scores(kind, queries, capacity, generator)
    live = torch.randint(0, capacity + 1, (queries,), generator=generator)
    live[0], live[-1] = capacity, 0
    live[1 % queries] = 300
    topk = 512
    ref_rows = torch.empty((queries, topk), dtype=torch.int32)
    ref_lens = torch.empty((queries,), dtype=torch.int32)
    _model_select(logits, None, live, topk, ref_rows, ref_lens, slices=1)
    balanced = gfx950.balanced_select_slices_gfx950(queries, capacity * 64)
    for slices in sorted({2, 3, balanced - 1, balanced}):
        rows = torch.empty_like(ref_rows)
        lens = torch.empty_like(ref_lens)
        _model_select(logits, None, live, topk, rows, lens, slices=slices)
        assert torch.equal(lens, ref_lens), slices
        assert torch.equal(rows, ref_rows), slices


# ------------------------------------------------------------ balanced scoring


def test_score_switch_is_off_by_default_and_overridable():
    assert gfx950._BALANCED_SCORE_ENV == "TOKENSPEED_DSV41_INDEX_BALANCED_SCORE"
    before = gfx950.balanced_score_ctas_gfx950()
    with gfx950.use_balanced_score(False):
        assert gfx950.balanced_score_ctas_gfx950() == gfx950._SCORE_CTAS == 16384
    with gfx950.use_balanced_score(True):
        assert gfx950.balanced_score_ctas_gfx950() == 32768
        assert gfx950.balanced_score_ctas_gfx950(full=False) == 16384
        with gfx950.use_balanced_score(True, 65536):
            assert gfx950.balanced_score_ctas_gfx950() == 65536
        assert gfx950.balanced_score_ctas_gfx950() == 32768
    assert gfx950.balanced_score_ctas_gfx950() == before
    with pytest.raises(ValueError):
        gfx950.use_balanced_score(True, 8192)


class _Launch:
    """Stands in for a Gluon kernel: records the grid of ``kernel[grid](...)``."""

    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.grids.append(grid)

        return launch


def _logits_grid(monkeypatch, queries, width, candidates=None, shared=False):
    topk_kernel, qtile_kernel = _Launch(), _Launch()
    monkeypatch.setattr(gfx950, "gluon_dsv41_index_topk_gfx950", topk_kernel)
    monkeypatch.setattr(gfx950, "gluon_dsv41_index_qtile_gfx950", qtile_kernel)
    pages = width // 64
    table = torch.zeros((1 if shared else queries, pages), dtype=torch.int32)
    if shared:
        table = table.expand(queries, -1)
    gfx950.dsv41_index_logits_gfx950(
        torch.zeros((queries, 32, 64), dtype=torch.uint8),
        torch.zeros((queries, 32), dtype=torch.int32),
        torch.zeros((queries, 32), dtype=torch.float32),
        torch.zeros((4, 64 * 68), dtype=torch.uint8),
        table,
        torch.zeros(queries, dtype=torch.int32),
        candidates,
        torch.empty((queries, width if candidates is None else 2048 * 8)),
        256,
    )
    return topk_kernel.grids, qtile_kernel.grids


@pytest.mark.parametrize(
    ("queries", "default", "balanced"),
    [(256, 64, 128), (190, 86, 172), (58, 282, 564), (1, 8192, 8192)],
)
def test_balanced_scoring_doubles_a_decode_tiles_ctas(
    monkeypatch, queries, default, balanced
):
    with gfx950.use_balanced_score(False):
        grids, _ = _logits_grid(monkeypatch, queries, RATIO2)
    assert grids == [(queries, default)]
    with gfx950.use_balanced_score(True):
        grids, _ = _logits_grid(monkeypatch, queries, RATIO2)
    assert grids == [(queries, balanced)]


def test_balanced_scoring_leaves_candidates_and_shared_tables(monkeypatch):
    candidates = torch.zeros((256, 2048), dtype=torch.int32)
    with gfx950.use_balanced_score(False):
        reindex, _ = _logits_grid(monkeypatch, 256, RATIO1, candidates)
        _, shared = _logits_grid(monkeypatch, 256, 1280 * 64, shared=True)
    with gfx950.use_balanced_score(True):
        assert _logits_grid(monkeypatch, 256, RATIO1, candidates)[0] == reindex
        assert _logits_grid(monkeypatch, 256, 1280 * 64, shared=True)[1] == shared
    assert reindex == [(256, 64)]
    assert shared == [(64, 320)]


@pytest.mark.parametrize("chunk", [64, 128])
@pytest.mark.parametrize("live", [0, 1, 127, 128, 129, 8191, 83_700, 330_000])
def test_any_split_count_scores_each_chunk_once_at_the_same_columns(chunk, live):
    """The scorer's CTA ``split`` of a row scores chunks ``split, split +
    splits, ...`` of ``chunk`` columns below the row's scored end: for any
    split count every chunk is scored once, with the same column bounds, so
    the logits do not depend on the grid."""
    end = (live + 7) // 8 * 8

    def chunks(splits):
        seen = []
        for split in range(splits):
            for start in range(split * chunk, end, splits * chunk):
                seen.append((start, min(end, start + chunk)))
        return sorted(seen)

    expected = [(s, min(end, s + chunk)) for s in range(0, end, chunk)]
    for splits in (16, 64, 128, 256, 564, 8192):
        assert chunks(splits) == expected
