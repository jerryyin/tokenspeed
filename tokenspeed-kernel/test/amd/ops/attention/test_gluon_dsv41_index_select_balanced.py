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

"""GPU only: the balanced gfx950 CSA2 row selection equals the default one.

``TOKENSPEED_DSV41_INDEX_BALANCED_SELECT`` (``use_balanced_select``) cuts
own-history rows (decode and verify rows, each reading its request's history)
into more column slices; the ids, their order, the boundary ties and the
lengths must not change. The references are the one-launch kernel (the split
launcher) and the switch-off ``index_topk`` call (end to end). The device-free
half (switch, slice counts, the driver's hint, a torch model of the contract)
is ``test_dsv41_index_balanced_select.py``.
"""

import pytest
import torch
from utils import is_cdna4

if not (torch.cuda.is_available() and is_cdna4()):
    pytest.skip("an AMD CDNA4 (gfx950) GPU is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (  # noqa: E402
    balanced_select_slices_gfx950,
    dsv41_index_logits_gfx950,
    launch_gluon_dsv41_index_topk_select_gfx950,
    launch_gluon_dsv41_index_topk_select_split_gfx950,
    split_select_slices_gfx950,
    use_balanced_score,
    use_balanced_select,
)

DEVICE = "cuda"
# The bench's spread16 context shares: one row in 16 holds the capacity.
SHARES = (1.0, 0.45, 0.35, 0.3, 0.27, 0.24, 0.22, 0.2, 0.18, 0.16, 0.14, 0.12)
SHARES = SHARES + (0.1, 0.08, 0.06, 0.04)


def _spread_live(rows, capacity, per_request=6):
    live = [
        int(capacity * SHARES[(r // per_request) % len(SHARES)]) - r % per_request
        for r in range(rows)
    ]
    live[-1] = 0
    return torch.tensor(live, dtype=torch.int32, device=DEVICE).clamp_min(0)


def _scores(kind, rows, width, generator):
    if kind == "randn":
        return torch.randn(rows, width, device=DEVICE, generator=generator)
    if kind == "ties":
        x = torch.randn(rows, width, device=DEVICE, generator=generator)
        return (x * 2).round()
    if kind == "equal":
        return torch.full((rows, width), 0.25, device=DEVICE)
    if kind == "recent":
        x = torch.randn(rows, width, device=DEVICE, generator=generator) - 4
        x[:, width // 2 :: 3] = 2.0
        return x
    raise AssertionError(kind)


def _select(fn, logits, live, topk, **kwargs):
    rows = torch.full((logits.shape[0], topk), -7, dtype=torch.int32, device=DEVICE)
    lens = torch.full((logits.shape[0],), -7, dtype=torch.int32, device=DEVICE)
    fn(logits, None, live, topk, rows, lens, **kwargs)
    return rows, lens


@pytest.mark.parametrize("kind", ["randn", "ties", "equal", "recent"])
@pytest.mark.parametrize("queries", [256, 190, 58])
@pytest.mark.parametrize("capacity", [131072, 65536])
def test_balanced_split_equals_one_launch(kind, queries, capacity):
    generator = torch.Generator(device=DEVICE).manual_seed(queries * 7 + capacity)
    logits = _scores(kind, queries, capacity, generator)
    live = _spread_live(queries, capacity)
    assert balanced_select_slices_gfx950(
        queries, capacity
    ) > split_select_slices_gfx950(queries, capacity)
    ref = _select(launch_gluon_dsv41_index_topk_select_gfx950, logits, live, 512)
    default = _select(
        launch_gluon_dsv41_index_topk_select_split_gfx950,
        logits,
        live,
        512,
        own_history=True,
    )
    with use_balanced_select(True):
        balanced = _select(
            launch_gluon_dsv41_index_topk_select_split_gfx950,
            logits,
            live,
            512,
            own_history=True,
        )
    for got in (default, balanced):
        assert torch.equal(got[1], ref[1])
        assert torch.equal(got[0], ref[0])


def _index_fixture(requests, pages, per_request=6):
    generator = torch.Generator(device=DEVICE).manual_seed(requests * 31 + pages)
    rows = requests * per_request
    cache = torch.zeros(1 + requests * pages, 64, 68, dtype=torch.uint8, device=DEVICE)
    keys = torch.randn(
        requests * pages * 64, 128, device=DEVICE, generator=generator
    ).to(torch.bfloat16)
    dsv41.cache_scatter(
        keys, cache, torch.arange(64, 64 + keys.shape[0], device=DEVICE), "index"
    )
    first = 1 + torch.arange(requests, device=DEVICE, dtype=torch.int32) * pages
    table = first[:, None] + torch.arange(pages, device=DEVICE, dtype=torch.int32)
    table = table.repeat_interleave(per_request, dim=0).contiguous()
    visible = _spread_live(rows, pages * 64, per_request)
    q = torch.randn(rows, 32, 128, device=DEVICE, generator=generator).to(
        torch.bfloat16
    )
    weights = (torch.randn(rows, 32, device=DEVICE, generator=generator) * 0.1).to(
        torch.bfloat16
    )
    return q, weights, cache, table, visible


@pytest.mark.parametrize("candidate_topk", [0, 64])
@pytest.mark.parametrize("requests", [50, 9])
def test_index_topk_balanced_equals_default(requests, candidate_topk):
    """A Mix round's decode window (6 verify rows a request, own page tables,
    unequal visible lengths, 256-row chunks) selects the same rows and
    candidate blocks with the switch on and off."""
    q, weights, cache, table, visible = _index_fixture(requests, 400)

    def run():
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            None,
            512,
            candidate_topk,
            8,
            256,
            256,
            None,
            None,
            None,
        )

    with use_balanced_select(False):
        default = run()
    with use_balanced_select(True):
        balanced = run()
    for a, b in zip(default, balanced, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("ctas", [32768, 65536])
@pytest.mark.parametrize("requests", [50, 9])
def test_balanced_scoring_writes_the_same_logits(requests, ctas):
    """The per-row scorer over a decode window with more CTAs writes the
    default launch's logits bit for bit (every column below each row's
    block-rounded visible width)."""
    q, weights, cache, table, visible = _index_fixture(requests, 400)
    from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import _pack_index_q

    values, scales, folded = _pack_index_q(q, weights.float())
    width = table.shape[1] * 64
    # The launcher's split cap binds: the balanced grid has more CTAs a row.
    rows = q.shape[0]
    chunks = -(-width // (64 if rows <= 64 else 128))
    assert min(chunks, max(16, 16384 // rows)) < min(chunks, max(16, ctas // rows))

    def run():
        logits = torch.full((q.shape[0], width), 7.0, device=DEVICE)
        dsv41_index_logits_gfx950(
            values, scales, folded, cache.flatten(1), table, visible, None, logits, 256
        )
        return logits

    with use_balanced_score(False):
        default = run()
    with use_balanced_score(True, ctas):
        balanced = run()
    assert torch.equal(default.view(torch.int32), balanced.view(torch.int32))


@pytest.mark.parametrize("candidate_topk", [0, 64])
def test_index_topk_balanced_select_and_score_equal_default(candidate_topk):
    q, weights, cache, table, visible = _index_fixture(50, 400)

    def run():
        return dsv41.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            None,
            512,
            candidate_topk,
            8,
            256,
            256,
            None,
            None,
            None,
        )

    with use_balanced_select(False), use_balanced_score(False):
        default = run()
    with use_balanced_select(True), use_balanced_score(True):
        balanced = run()
    for a, b in zip(default, balanced, strict=True):
        assert torch.equal(a, b)
