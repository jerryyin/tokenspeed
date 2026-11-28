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

"""The gfx950 split CSA2 row selector equals the one-launch selector exactly.

The split launcher (``launch_gluon_dsv41_index_topk_select_split_gfx950``)
must return the same ids, in the same order, with the same boundary-tie
choice and the same lengths as ``launch_gluon_dsv41_index_topk_select_gfx950``
for every input: the selection decides which KV rows attention reads. The
reference here is the one-launch kernel itself, not torch: it fixes the
gfx950 tie rule (lowest columns; -0.0 ranks below +0.0; NaN never picked).
"""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 (gfx950) is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (  # noqa: E402
    gluon_dsv41_index_topk_select_gfx950,
    launch_gluon_dsv41_index_topk_select_gfx950,
    launch_gluon_dsv41_index_topk_select_split_gfx950,
    split_select_slices_gfx950,
)

DEVICE = "cuda"
# Slice counts: the launcher's choice, uneven splits, and the most slices.
SLICES = (None, 2, 3, 7, 16)


def _run(fn, logits, candidates, topk, live_widths=None, take=None, **kwargs):
    rows = torch.full((logits.shape[0], topk), -7, dtype=torch.int32, device=DEVICE)
    lens = torch.full((logits.shape[0],), -7, dtype=torch.int32, device=DEVICE)
    fn(logits, candidates, live_widths, topk, rows, lens, take=take, **kwargs)
    return rows, lens


def _assert_same(logits, candidates, topk, live_widths=None, take=None, slices=SLICES):
    ref_rows, ref_lens = _run(
        launch_gluon_dsv41_index_topk_select_gfx950,
        logits,
        candidates,
        topk,
        live_widths,
        take,
    )
    for s in slices:
        rows, lens = _run(
            launch_gluon_dsv41_index_topk_select_split_gfx950,
            logits,
            candidates,
            topk,
            live_widths,
            take,
            slices=s,
        )
        assert torch.equal(lens, ref_lens), f"slices={s}"
        assert torch.equal(rows, ref_rows), f"slices={s}"


def _scores(kind, rows, width, generator):
    """Adversarial score rows of one kind."""
    if kind == "randn":
        x = torch.randn(rows, width, device=DEVICE, generator=generator)
    elif kind == "ties":
        # Few distinct values: the boundary bin and the threshold are ties.
        x = torch.randn(rows, width, device=DEVICE, generator=generator)
        x = (x * 2).round()
    elif kind == "equal":
        # Every score equal: forces the multi-pass fallback, lowest columns win.
        x = torch.full((rows, width), 0.25, device=DEVICE)
    elif kind == "ramp_up":
        # The top scores sit in the last columns (one region overflows).
        x = torch.arange(width, device=DEVICE, dtype=torch.float32).expand(rows, -1)
        x = x.contiguous()
    elif kind == "ramp_down":
        x = torch.arange(width, 0, -1, device=DEVICE, dtype=torch.float32)
        x = x.expand(rows, -1).contiguous()
    elif kind == "sparse":
        # Mostly -inf with a few finite scores, some rows all -inf.
        x = torch.randn(rows, width, device=DEVICE, generator=generator)
        keep = torch.rand(rows, width, device=DEVICE, generator=generator) < 0.002
        x = x.masked_fill(~keep, -torch.inf)
        x[-1] = -torch.inf
    elif kind == "specials":
        # +inf, NaN, signed zeros and denormals among ties at zero.
        x = torch.zeros(rows, width, device=DEVICE)
        pick = torch.rand(rows, width, device=DEVICE, generator=generator)
        x = torch.where(pick < 0.3, torch.full_like(x, -0.0), x)
        x = torch.where(pick > 0.999, torch.full_like(x, torch.inf), x)
        x = torch.where((pick > 0.5) & (pick < 0.501), torch.nan, x)
        x = torch.where((pick > 0.6) & (pick < 0.605), torch.full_like(x, 1e-40), x)
        x = torch.where((pick > 0.7) & (pick < 0.71), -torch.inf, x)
    elif kind == "slice_edges":
        # Equal maxima on both sides of every 256-column boundary.
        x = torch.randn(rows, width, device=DEVICE, generator=generator) - 10
        if width > 255:
            edges = torch.arange(255, width, 256, device=DEVICE)
            x[:, edges] = 5.0
            x[:, (edges + 1).clamp(max=width - 1)] = 5.0
    else:
        raise AssertionError(kind)
    return x


KINDS = (
    "randn",
    "ties",
    "equal",
    "ramp_up",
    "ramp_down",
    "sparse",
    "specials",
    "slice_edges",
)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("rows", "width"),
    [
        (1, 100),  # below k
        (2, 511),
        (6, 512),
        (8, 4099),  # not a multiple of four columns
        (6, 8192),
        (3, 60000),  # ratio-2 full scan at 120k tokens
        (6, 120000),  # ratio-1 full scan at 120k tokens
        (1, 300001),
    ],
)
def test_split_full_scan_matches_one_launch(kind, rows, width):
    generator = torch.Generator(device=DEVICE).manual_seed(width * 31 + rows)
    _assert_same(_scores(kind, rows, width, generator), None, 512)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("kind", ["randn", "ties", "equal"])
def test_split_live_widths_match_one_launch(dtype, kind):
    # Page-table-capacity rows: only the visible prefix may be finite.
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    rows, width = 8, 131072
    logits = _scores(kind, rows, width, generator)
    visible = torch.tensor(
        [0, 1, 511, 513, 4097, 60001, 131072, 2**31 - 1], device=DEVICE
    )
    columns = torch.arange(width, device=DEVICE)
    logits = logits.masked_fill(columns[None] >= visible[:, None], -torch.inf)
    _assert_same(logits, None, 512, live_widths=visible.to(dtype))
    # Strided live widths.
    strided = torch.empty(rows * 3, dtype=dtype, device=DEVICE)[::3]
    strided.copy_(visible)
    _assert_same(logits, None, 512, live_widths=strided)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("kind", ["randn", "ties", "equal", "sparse"])
@pytest.mark.parametrize(
    ("rows", "blocks"),
    [
        (6, 512),  # candidate layers: 512 candidate blocks of 8 rows
        (8, 2048),
        (1, 37500),  # a full ratio-1 row through block ids
    ],
)
def test_split_candidates_match_one_launch(dtype, ordered, kind, rows, blocks):
    generator = torch.Generator(device=DEVICE).manual_seed(blocks + rows)
    logits = _scores(kind, rows, blocks * 8, generator)
    ids = torch.stack(
        [
            torch.randperm(1 << 22, device=DEVICE, generator=generator)[:blocks]
            for _ in range(rows)
        ]
    )
    if ordered:
        ids = ids.sort(dim=1).values
    _assert_same(logits, ids.to(dtype), 512)


@pytest.mark.parametrize("topk", [1, 16, 300, 512, 2048])
@pytest.mark.parametrize("take", [None, 0, 1, 7])
def test_split_topk_and_take_match_one_launch(topk, take):
    generator = torch.Generator(device=DEVICE).manual_seed(topk)
    take = None if take is None else min(take, topk)
    for kind in ("randn", "ties", "equal"):
        logits = _scores(kind, 4, 50000, generator)
        _assert_same(logits, None, topk, take=take)


def test_split_block_select_shape_matches_one_launch():
    # The block selector's second step: block maxima with take < topk and
    # live block counts, the newest block forced in as +inf.
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    rows, blocks = 6, 15000
    maxima = _scores("ties", rows, blocks, generator)
    maxima[:, 100] = torch.inf
    counts = torch.tensor([0, 1, 512, 7000, 15000, 14999], device=DEVICE)
    columns = torch.arange(blocks, device=DEVICE)
    maxima = maxima.masked_fill(columns[None] >= counts[:, None], -torch.inf)
    _assert_same(maxima, None, 512, live_widths=counts.to(torch.int32), take=400)


def test_split_slices_choice_and_bounds():
    assert split_select_slices_gfx950(0, 100000) == 1
    assert split_select_slices_gfx950(6, 4096) == 1
    for rows in (1, 6, 24, 48, 256, 1024):
        for width in (1, 8192, 60000, 120000, 300001):
            s = split_select_slices_gfx950(rows, width)
            assert 1 <= s <= 16
    with pytest.raises(ValueError):
        _run(
            launch_gluon_dsv41_index_topk_select_split_gfx950,
            torch.zeros(2, 64, device=DEVICE),
            None,
            16,
            slices=0,
        )


def test_split_replays_in_a_cuda_graph():
    generator = torch.Generator(device=DEVICE).manual_seed(9)
    logits = _scores("ties", 6, 120000, generator)
    ref_rows, ref_lens = _run(
        launch_gluon_dsv41_index_topk_select_gfx950, logits, None, 512
    )
    rows = torch.empty_like(ref_rows)
    lens = torch.empty_like(ref_lens)

    def launch():
        launch_gluon_dsv41_index_topk_select_split_gfx950(
            logits, None, None, 512, rows, lens
        )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    rows.fill_(-7)
    lens.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(rows, ref_rows)
    assert torch.equal(lens, ref_lens)
    # New scores in the same buffer replay to the new selection.
    logits.copy_(_scores("randn", 6, 120000, generator))
    ref_rows, ref_lens = _run(
        launch_gluon_dsv41_index_topk_select_gfx950, logits, None, 512
    )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(rows, ref_rows)
    assert torch.equal(lens, ref_lens)


def test_split_shapes_share_one_binary():
    generator = torch.Generator(device=DEVICE).manual_seed(2)
    limits = torch.full((3,), 9000, dtype=torch.int32, device=DEVICE)
    # Warm the split and merge specializations (vector loads, with and
    # without live widths).
    logits = _scores("randn", 3, 20000, generator)
    _run(launch_gluon_dsv41_index_topk_select_split_gfx950, logits, None, 512)
    _run(
        launch_gluon_dsv41_index_topk_select_split_gfx950,
        logits,
        None,
        512,
        live_widths=limits,
    )
    # Row strides stay multiples of 16 elements, as table capacities are.
    with assert_no_triton_compile(gluon_dsv41_index_topk_select_gfx950):
        for rows, width in ((1, 60000), (6, 120000), (24, 300000), (2, 9216)):
            logits = _scores("randn", rows, width, generator)
            _run(launch_gluon_dsv41_index_topk_select_split_gfx950, logits, None, 512)
            _run(
                launch_gluon_dsv41_index_topk_select_split_gfx950,
                logits,
                None,
                512,
                live_widths=torch.full(
                    (rows,), width // 3, dtype=torch.int32, device=DEVICE
                ),
            )
