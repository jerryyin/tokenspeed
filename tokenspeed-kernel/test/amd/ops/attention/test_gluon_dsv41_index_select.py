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

"""GFX950/GFX1250 CSA2 row selection matches the torch top-k selection."""

import os

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4, is_cdna5

if not (is_cdna4() or is_cdna5()):
    pytest.skip("AMD CDNA4 or CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (  # noqa: E402
    select_rows_torch,
)

if is_cdna4():
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        indexer as gfx950_indexer,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        gluon_dsv41_index_topk_select_gfx950 as select_kernel,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        launch_gluon_dsv41_index_topk_select_gfx950 as launch_select,
    )
else:
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41.topk import (
        gluon_dsv41_index_topk_select_gfx1250 as select_kernel,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41.topk import (
        launch_gluon_dsv41_index_topk_select_gfx1250 as launch_select,
    )

DEVICE = "cuda"
# Largest selection capacity each launcher accepts.
MAX_TOPK = 2048 if is_cdna4() else 1024


def _logits(queries, width, generator, levels=None):
    logits = torch.randn(queries, width, device=DEVICE, generator=generator)
    if levels is not None:
        # Few distinct values: many equal-score ties at the boundary.
        logits = (logits * levels).round()
    visible = torch.randint(
        0, width + 1, (queries,), device=DEVICE, generator=generator
    )
    visible[0] = width
    visible[-1] = 0
    columns = torch.arange(width, device=DEVICE)
    return logits.masked_fill(columns[None] >= visible[:, None], -torch.inf)


def _candidates(queries, width, ordered, generator):
    blocks = torch.stack(
        [
            torch.randperm(1 << 20, device=DEVICE, generator=generator)[: width // 8]
            for _ in range(queries)
        ]
    )
    if ordered:
        blocks = blocks.sort(dim=1).values
    return blocks.to(torch.int32)


def _select(fn, logits, candidates, topk, live_widths=None):
    rows = torch.empty(logits.shape[0], topk, dtype=torch.int32, device=DEVICE)
    lens = torch.empty(logits.shape[0], dtype=torch.int32, device=DEVICE)
    fn(logits, candidates, live_widths, topk, rows, lens)
    return rows, lens


@pytest.mark.parametrize(
    ("queries", "width", "topk", "candidates"),
    [
        (192, 2048, 512, None),
        (192, 4608, 512, "ordered"),
        (64, 16384, 512, "shuffled"),
        (16, 32768, MAX_TOPK, "shuffled"),
        (8, 100, 512, None),
        (16, 3000, 300, "ordered"),
        (16, 777, 1, None),
        # Rows past 64K columns: the gfx950 select splits a call of at most 6
        # rows into chunks, and selects more rows whole.
        (6, 151000, 512, None),
        (6, 302000, 512, "shuffled"),
        (24, 302000, 512, "shuffled"),
        # 288+ rows of at most 64K columns: the gfx950 select's 8-wave rows
        # (prefill windows, candidate consumers of 48+ requests).
        (288, 16384, 512, "shuffled"),
        (600, 36864, 512, None),
        (1024, 12288, MAX_TOPK, "ordered"),
    ],
)
def test_select_matches_torch(queries, width, topk, candidates):
    generator = torch.Generator(device=DEVICE).manual_seed(width)
    logits = _logits(queries, width, generator)
    blocks = (
        None
        if candidates is None
        else _candidates(queries, width, candidates == "ordered", generator)
    )
    rows, lens = _select(launch_select, logits, blocks, topk)
    ref_rows, ref_lens = _select(select_rows_torch, logits, blocks, topk)
    assert torch.equal(lens, ref_lens)
    assert torch.equal(rows, ref_rows)


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 select's wave count")
def test_select_waves_follow_rows_and_width():
    """8 waves a row for an unsplit call of 288+ rows at most 64K columns
    wide, 16 for fewer rows, wider (capacity) rows and split calls."""
    w = gfx950_indexer.select_warps
    assert w(288, 65536) == w(8192, 12288) == gfx950_indexer._SELECT_BATCH_WARPS == 8
    assert w(287, 16384) == w(4096, 65537) == w(288, 16384, 2) == 16
    assert w(1, 64) == gfx950_indexer._SELECT_WARPS


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 select's wave count")
def test_select_batch_warps_switch_keeps_16_waves_when_off(monkeypatch):
    """TOKENSPEED_DSV41_SELECT_BATCH_WARPS: unset or empty is 8 (the default),
    16 keeps every call on 16 waves (REGION 512, the launch before the
    8-wave one), anything else refused."""
    env = "TOKENSPEED_DSV41_SELECT_BATCH_WARPS"
    read = gfx950_indexer.select_batch_warps_from_env
    assert read({}) == read({env: ""}) == read({env: "8"}) == 8
    assert read({env: "16"}) == 16
    for bad in ("4", "32", "eight"):
        with pytest.raises(ValueError, match=env):
            read({env: bad})
    assert gfx950_indexer._SELECT_BATCH_WARPS == read(os.environ)
    monkeypatch.setattr(gfx950_indexer, "_SELECT_BATCH_WARPS", 16)
    w = gfx950_indexer.select_warps
    for args in ((288, 65536), (8192, 12288), (287, 16384), (288, 16384, 2), (1, 64)):
        assert w(*args) == gfx950_indexer._SELECT_WARPS == 16


@pytest.mark.parametrize("queries", [287, 288])
def test_select_batch_live_widths_match_torch(queries):
    """A prefill window's tile at both wave counts: rows bounded by live
    widths (growing with the row) select exactly torch's rows."""
    generator = torch.Generator(device=DEVICE).manual_seed(queries)
    width = 20480
    logits = torch.randn(queries, width, device=DEVICE, generator=generator)
    visible = torch.linspace(width // 2, width, queries, device=DEVICE).to(torch.int32)
    columns = torch.arange(width, device=DEVICE)
    logits = logits.masked_fill(columns[None] >= visible[:, None], -torch.inf)
    rows, lens = _select(launch_select, logits, None, 512, live_widths=visible)
    ref_rows, ref_lens = _select(select_rows_torch, logits, None, 512)
    assert torch.equal(lens, ref_lens)
    assert torch.equal(rows, ref_rows)


def test_select_live_widths_skip_the_dead_tail_of_capacity_rows():
    # Full selection scores a page-table-capacity row but only the visible
    # prefix is finite; bounding the scan must not change the picks.
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    queries, width, topk = 48, 65536, 512
    logits = torch.full((queries, width), -torch.inf, device=DEVICE)
    visible = torch.randint(0, 4097, (queries,), device=DEVICE, generator=generator)
    visible[0], visible[1] = 0, 4096
    for q in range(queries):
        n = int(visible[q])
        logits[q, :n] = torch.randn(n, device=DEVICE, generator=generator)
    rows, lens = _select(
        launch_select,
        logits,
        None,
        topk,
        live_widths=visible.to(torch.int32),
    )
    ref_rows, ref_lens = _select(select_rows_torch, logits, None, topk)
    assert torch.equal(lens, ref_lens)
    assert torch.equal(rows, ref_rows)


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 select splits wide rows")
def test_split_select_live_widths_end_mid_chunk():
    # Live widths that end inside a chunk, and chunks wholly past a row's
    # live width, select as the whole row does.
    generator = torch.Generator(device=DEVICE).manual_seed(6)
    queries, width, topk = 6, 140000, 512
    logits = _logits(queries, width, generator)
    visible = torch.tensor(
        [width, 70001, 3000, 0, 139999, 65537], dtype=torch.int32, device=DEVICE
    )
    assert gfx950_indexer._select_chunks(queries, width, topk) > 1
    rows, lens = _select(launch_select, logits, None, topk, live_widths=visible)
    columns = torch.arange(width, device=DEVICE)
    live = logits.masked_fill(columns[None] >= visible[:, None].long(), -torch.inf)
    ref_rows, ref_lens = _select(select_rows_torch, live, None, topk)
    assert torch.equal(lens, ref_lens)
    assert torch.equal(rows, ref_rows)


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 select splits wide rows")
@pytest.mark.parametrize("candidates", [None, "ordered"])
def test_split_select_keeps_the_whole_row_ties_and_order(monkeypatch, candidates):
    # Few distinct scores tie across chunk boundaries at the take boundary:
    # the chunks' picks keep the lowest columns, as the one-program select.
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    queries, width, topk = 6, 120000, 512
    logits = _logits(queries, width, generator, levels=2)
    blocks = (
        None
        if candidates is None
        else _candidates(queries, width, candidates == "ordered", generator)
    )
    assert gfx950_indexer._select_chunks(queries, width, topk) > 1
    rows, lens = _select(launch_select, logits, blocks, topk)
    monkeypatch.setattr(gfx950_indexer, "_select_chunks", lambda *args: 1)
    whole_rows, whole_lens = _select(launch_select, logits, blocks, topk)
    assert torch.equal(lens, whole_lens)
    assert torch.equal(rows, whole_rows)


def test_select_boundary_ties_pick_an_equivalent_subset():
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    queries, width, topk = 32, 4096, 512
    logits = _logits(queries, width, generator, levels=4)
    rows, lens = _select(launch_select, logits, None, topk)
    ref_rows, ref_lens = _select(select_rows_torch, logits, None, topk)
    assert torch.equal(lens, ref_lens)
    for q in range(queries):
        n = int(lens[q])
        picked = rows[q, :n].long()
        assert torch.all(picked[1:] > picked[:-1])
        assert torch.all(rows[q, n:] == -1)
        # Same multiset of selected scores as torch.topk.
        assert torch.equal(
            logits[q, picked].sort().values,
            logits[q, ref_rows[q, :n].long()].sort().values,
        )


def test_select_signed_zero_boundary_ties_keep_lowest_columns():
    if not is_cdna5():
        pytest.skip("the gfx950 selector orders -0.0 below +0.0")
    queries, width, topk = 2, 64, 8
    logits = torch.zeros(queries, width, device=DEVICE)
    logits[:, :4] = 1.0
    logits[:, 4::2] = -0.0
    rows, lens = _select(launch_select, logits, None, topk)
    assert torch.all(lens == topk)
    expected = torch.arange(topk, dtype=torch.int32, device=DEVICE)
    assert torch.equal(rows, expected.expand(queries, topk))


def test_select_batch_shapes_share_one_binary():
    generator = torch.Generator(device=DEVICE).manual_seed(2)
    select = launch_select

    def limits(queries, width):
        return torch.full((queries,), width // 2, dtype=torch.int32, device=DEVICE)

    # The one-program and the split selects (rows past 64K columns split over
    # many programs), each with a row stride of each divisibility class.
    for queries, width in ((3, 1000), (3, 1024), (3, 70000), (3, 70008)):
        _select(select, _logits(queries, width, generator), None, 512)
        _select(
            select,
            _logits(queries, width, generator),
            None,
            512,
            limits(queries, width),
        )
    with assert_no_triton_compile(select_kernel):
        for queries, width in (
            (2, 64),
            (32, 2048),
            (192, 4608),
            (7, 16384),
            (5, 90000),
            (24, 151000),
            (6, 302000),
        ):
            logits = _logits(queries, width, generator)
            _select(select, logits, None, 512)
            _select(select, logits, None, 512, limits(queries, width))


def test_select_rejects_layouts_the_kernel_would_misaddress():
    generator = torch.Generator(device=DEVICE).manual_seed(4)
    queries, width, topk = 4, 64, 16
    logits = _logits(queries, width, generator)
    candidates = _candidates(queries, 2 * width, True, generator)
    rows = torch.empty(queries, topk, dtype=torch.int32, device=DEVICE)
    lens = torch.empty(queries, dtype=torch.int32, device=DEVICE)
    launch = launch_select
    for bad in (
        # Strided candidates would map picks to the wrong block ids.
        dict(candidates=candidates[:, ::2]),
        # Too few candidate blocks for the logits width reads past each row.
        dict(candidates=candidates[:, : width // 8 - 1]),
        dict(row_out=rows[:, : topk - 1]),
        dict(row_lens=torch.empty(2 * queries, dtype=torch.int32, device=DEVICE)[::2]),
        dict(live_widths=torch.empty(queries + 1, dtype=torch.int32, device=DEVICE)),
    ):
        args = dict(
            logits=logits,
            candidates=candidates[:, : width // 8],
            live_widths=None,
            topk=topk,
            row_out=rows,
            row_lens=lens,
        )
        args.update(bad)
        with pytest.raises(ValueError):
            launch(**args)


def _order_keys(logits):
    """The selectors' FP32 order key as int64 (larger value, larger key; -0.0
    below +0.0), -1 for columns that are not finite-or-+inf (-inf, NaN)."""
    bits = logits.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = torch.where(bits >= 2**31, 0xFFFFFFFF - bits, bits + 2**31)
    return torch.where(logits > -torch.inf, key, -1)


def _exact_select(logits, candidates, live_widths, topk, take=None):
    """The served select's selections, exactly: each row's K = min(take,
    finite count) largest finite logits by the order key, boundary ties to the
    lowest columns; their ids (columns, or candidate rows) ascending, then -1;
    and K."""
    queries, width = logits.shape
    take = topk if take is None else take
    key = _order_keys(logits)
    if live_widths is not None:
        columns = torch.arange(width, device=DEVICE)
        key = key.masked_fill(columns[None] >= live_widths[:, None].long(), -1)
    k = min(take, width)
    # A stable descending sort keeps equal keys in column order.
    order = torch.sort(key, dim=1, descending=True, stable=True).indices[:, :k]
    count = torch.clamp((key >= 0).sum(dim=1), max=k)
    valid = torch.arange(k, device=DEVICE)[None] < count[:, None]
    ids = order.long()
    if candidates is not None:
        ids = candidates.gather(1, ids // 8).long() * 8 + ids % 8
    ids = torch.where(valid, ids, torch.iinfo(torch.int64).max).sort(dim=1).values
    ids = ids.masked_fill(ids == torch.iinfo(torch.int64).max, -1)
    rows = torch.full((queries, topk), -1, dtype=torch.int32, device=DEVICE)
    rows[:, :k] = ids.to(torch.int32)
    return rows, count.to(torch.int32)


def _adversarial_logits(queries, width, generator, kind):
    """Rows whose top-k boundary the radix digits find hard: ``levels`` (few
    distinct values: long runs of equal keys), ``digits`` (keys sharing their
    top 11 or 22 bits, so the second and third digits decide), ``zeros``
    (+0.0 and -0.0 ties), ``specials`` (NaN, +inf, -inf among finite values),
    ``constant`` (one value: every pick is a boundary tie), ``sparse`` (fewer
    finite columns than the picks)."""
    x = torch.randn(queries, width, device=DEVICE, generator=generator)
    if kind == "levels":
        x = (x * 2).round()
    elif kind == "digits":
        base = torch.tensor(1.5, device=DEVICE).view(torch.int32)
        low = torch.randint(
            0, 1 << 12, (queries, width), device=DEVICE, generator=generator
        )
        x = (base + low.to(torch.int32)).view(torch.float32)
        # Every fourth row spreads its keys over the second digit too.
        x[::4] = (base + (low[::4].to(torch.int32) << 10)).view(torch.float32)
    elif kind == "zeros":
        sign = torch.rand(queries, width, device=DEVICE, generator=generator) < 0.5
        x = torch.where(sign, -0.0, 0.0)
        x[:, ::7] = 1.0
    elif kind == "specials":
        r = torch.rand(queries, width, device=DEVICE, generator=generator)
        x = torch.where(r < 0.02, torch.nan, x)
        x = torch.where((r >= 0.02) & (r < 0.025), torch.inf, x)
        x = torch.where((r >= 0.025) & (r < 0.2), -torch.inf, x)
        x = torch.where((r >= 0.2) & (r < 0.21), -torch.nan, x)
    elif kind == "constant":
        x = torch.full((queries, width), 0.25, device=DEVICE)
    elif kind == "sparse":
        r = torch.rand(queries, width, device=DEVICE, generator=generator)
        x = torch.where(r < 300 / width, x, -torch.inf)
    return x


def _radix(monkeypatch, mode, reg_chunks):
    monkeypatch.setattr(gfx950_indexer, "_RADIX_MODE", mode)
    monkeypatch.setattr(gfx950_indexer, "_RADIX_REG_CHUNKS", reg_chunks)


_RADIX_WIDTHS = [64, 1000, 4096, 4097, 12288, 16384, 16385, 20480, 36864]
_RADIX_KINDS = ["random", "levels", "digits", "zeros", "specials", "constant", "sparse"]


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 one-read radix select")
@pytest.mark.parametrize("width", _RADIX_WIDTHS)
@pytest.mark.parametrize("kind", _RADIX_KINDS)
@pytest.mark.parametrize("keys", ["regs", "lds"])
def test_radix_select_is_the_two_pass_selection(monkeypatch, width, kind, keys):
    """Both one-read radix selects (register and LDS keys) write exactly the
    two-pass select's rows and lengths, and both are the exact rule
    (_exact_select), on adversarial boundaries and live widths."""
    reg_chunks = 4 if keys == "regs" else 0
    _radix(monkeypatch, "1", reg_chunks)
    kernel = gfx950_indexer.radix_select_kernel(64, width)
    if keys == "regs" and kernel != "regs":
        pytest.skip("rows this wide keep their keys in LDS")
    assert kernel == keys
    generator = torch.Generator(device=DEVICE).manual_seed(width * 31 + len(kind))
    queries = 64
    logits = _adversarial_logits(queries, width, generator, kind)
    visible = torch.randint(
        0, width + 1, (queries,), device=DEVICE, generator=generator
    )
    visible[0], visible[1], visible[2] = width, 0, min(width, 511)
    visible = visible.to(torch.int32)
    for live in (None, visible):
        rows, lens = _select(launch_select, logits, None, 512, live)
        _radix(monkeypatch, "0", reg_chunks)
        old_rows, old_lens = _select(launch_select, logits, None, 512, live)
        _radix(monkeypatch, "1", reg_chunks)
        ref_rows, ref_lens = _exact_select(logits, None, live, 512)
        assert torch.equal(old_lens, ref_lens) and torch.equal(old_rows, ref_rows)
        assert torch.equal(lens, old_lens)
        assert torch.equal(rows, old_rows)


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 one-read radix select")
@pytest.mark.parametrize("candidates", ["ordered", "shuffled"])
@pytest.mark.parametrize("kind", ["random", "levels", "constant"])
@pytest.mark.parametrize("keys", ["regs", "lds"])
def test_radix_select_candidates_and_take(monkeypatch, candidates, kind, keys):
    """Candidate consumers (16,384 candidate columns, ids through their
    blocks, sorted) and the source's block select (take below topk, 2,048
    picks) select as the two-pass select does."""
    _radix(monkeypatch, "1", 4 if keys == "regs" else 0)
    generator = torch.Generator(device=DEVICE).manual_seed(11 + len(kind))
    queries, width = 48, 16384
    logits = _adversarial_logits(queries, width, generator, kind)
    blocks = _candidates(queries, width, candidates == "ordered", generator)
    rows, lens = _select(launch_select, logits, blocks, 512)
    _radix(monkeypatch, "0", 4)
    old_rows, old_lens = _select(launch_select, logits, blocks, 512)
    ref_rows, ref_lens = _exact_select(logits, blocks, None, 512)
    assert torch.equal(old_rows, ref_rows) and torch.equal(old_lens, ref_lens)
    assert torch.equal(lens, old_lens) and torch.equal(rows, old_rows)
    # The block select's call: 2,048 picks a row, take below the capacity.
    width = 8192
    logits = _adversarial_logits(queries, width, generator, kind)
    visible = torch.randint(
        0, width + 1, (queries,), device=DEVICE, generator=generator
    )
    visible = visible.to(torch.int32)
    out = {}
    for mode in ("1", "0"):
        _radix(monkeypatch, mode, 4 if keys == "regs" else 0)
        r = torch.empty(queries, 2048, dtype=torch.int32, device=DEVICE)
        n = torch.empty(queries, dtype=torch.int32, device=DEVICE)
        launch_select(logits, None, visible, 2048, r, n, take=1500)
        out[mode] = (r, n)
    ref_rows, ref_lens = _exact_select(logits, None, visible, 2048, take=1500)
    assert torch.equal(out["0"][0], ref_rows) and torch.equal(out["0"][1], ref_lens)
    assert torch.equal(out["1"][0], out["0"][0]) and torch.equal(
        out["1"][1], out["0"][1]
    )


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 one-read radix select")
def test_radix_select_window_rows(monkeypatch):
    """A prefill window's call: 288+ rows, live widths growing with the row,
    taken by the radix select when forced (=1; the default keeps the two-pass
    select there), selects as the two-pass select does."""
    _radix(monkeypatch, "1", 4)
    generator = torch.Generator(device=DEVICE).manual_seed(12)
    for queries, width in ((288, 12288), (1024, 20480), (512, 36864)):
        assert gfx950_indexer.radix_select_acts(queries, width)
        logits = torch.randn(queries, width, device=DEVICE, generator=generator)
        visible = torch.linspace(width // 2, width, queries, device=DEVICE).to(
            torch.int32
        )
        rows, lens = _select(launch_select, logits, None, 512, visible)
        _radix(monkeypatch, "0", 4)
        old_rows, old_lens = _select(launch_select, logits, None, 512, visible)
        _radix(monkeypatch, "1", 4)
        assert torch.equal(lens, old_lens) and torch.equal(rows, old_rows)


@pytest.mark.skipif(not is_cdna4(), reason="the gfx950 one-read radix select")
def test_radix_select_route(monkeypatch):
    """Which select an unsplit call takes: by default (auto) the radix select
    for 288+ rows of candidates or more than 512 picks while its keys fit
    (registers to 16,384 columns, LDS to 36,864; with candidates to 32,768,
    or 28,672 at 2,048 picks), else the two-pass select; =1 for every call
    whose keys fit."""
    k = gfx950_indexer.radix_select_kernel
    _radix(monkeypatch, "auto", 4)
    assert k(8192, 12288) is None and k(8192, 36864) is None
    assert k(287, 16384, 512, True) is None and k(288, 16384, 512, True) == "regs"
    assert k(540, 16384, 512, True) == "regs" and k(8192, 8192, 2048) == "regs"
    assert k(8192, 36864, 2048) == "lds" and k(8192, 36865, 2048) is None
    assert k(8192, 36864, 512, True) is None and k(8192, 32768, 512, True) == "lds"
    assert k(8192, 32768, 2048, True) is None and k(8192, 28672, 2048, True) == "lds"
    _radix(monkeypatch, "1", 4)
    assert k(288, 12288) == "regs" and k(8192, 16385) == "lds"
    assert k(8192, 36864) == "lds" and k(8192, 36865) is None
    _radix(monkeypatch, "1", 4)
    assert k(1, 64) == "regs"
    _radix(monkeypatch, "1", 0)
    assert k(1, 64) == "lds"
    _radix(monkeypatch, "0", 4)
    assert k(8192, 12288) is None
