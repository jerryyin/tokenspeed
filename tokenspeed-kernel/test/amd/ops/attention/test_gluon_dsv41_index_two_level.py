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

"""Two-level (block-maxima) CSA2 selection selects the one-level ids.

The device-free tests check the chain's contract in torch on random and
adversarial logits (clustered, tied, signed zeros, holes, short rows), the
AMD adapter's dispatch between one and two levels, and the gfx950
registration. The GPU tests (gfx950) check the walk's block maxima against
the per-row scorer's logits bit for bit and the served call's outputs
against the one-level path's.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import gluon as gluon_backend
from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi

pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")


def _ordered(logits, live, topk):
    rows, lens = _outputs(logits.shape[0], topk)
    gi.select_rows_ordered_torch(logits, None, live, topk, rows, lens)
    return rows, lens


def _two_level(logits, live, topk):
    rows, lens = _outputs(logits.shape[0], topk)
    gi.select_rows_two_level_torch(logits, live, topk, rows, lens)
    return rows, lens


def _outputs(queries, topk):
    return (
        torch.full((queries, topk), -7, dtype=torch.int32),
        torch.full((queries,), -7, dtype=torch.int32),
    )


def _logits(case, queries, width, seed):
    """FP32 [queries, width] logits of one adversarial family."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((queries, width), generator=g)
    if case == "gaussian":
        return x
    if case == "clustered":
        # Few distinct values: long runs of equal logits at the boundary.
        return (x * 4).round() / 4
    if case == "bf16_relu_sums":
        # Serving-like: weighted relu sums rounded through BF16, many equal.
        heads = torch.randn((queries, width, 4), generator=g).clamp_min(0)
        w = torch.randn((queries, 1, 4), generator=g)
        return (heads * w).sum(-1).to(torch.bfloat16).to(torch.float32)
    if case == "all_tied":
        return torch.full((queries, width), 0.5)
    if case == "signed_zeros":
        # -0.0 ranks below +0.0 in the selector's order.
        pick = torch.randint(0, 3, (queries, width), generator=g)
        return torch.where(
            pick == 0, torch.tensor(-0.0), torch.where(pick == 1, 0.0, -1.0)
        )
    if case == "holes":
        # -inf and NaN columns are never selected.
        x[torch.rand((queries, width), generator=g) < 0.3] = -torch.inf
        x[torch.rand((queries, width), generator=g) < 0.05] = torch.nan
        return x
    if case == "concentrated":
        # The top columns crowd few blocks: whole blocks of high logits.
        x = x - 10
        hot = torch.randint(0, width // 8, (queries, 64), generator=g)
        for q in range(queries):
            for b in hot[q].tolist():
                x[q, b * 8 : b * 8 + 8] = 5 + torch.rand(8, generator=g)
        return x
    if case == "one_per_block":
        # Every block holds one high logit and seven low ones.
        x = x - 10
        x[:, ::8] = torch.rand((queries, (width + 7) // 8), generator=g)[
            :, : x[:, ::8].shape[1]
        ]
        return x
    if case == "ramp_ties":
        # Equal block maxima everywhere, unequal runner-up logits.
        x = torch.zeros((queries, width))
        x[:, ::8] = 1.0
        x[:, 1::8] = torch.rand((queries, x[:, 1::8].shape[1]), generator=g)
        return x
    raise AssertionError(case)


_CASES = [
    "gaussian",
    "clustered",
    "bf16_relu_sums",
    "all_tied",
    "signed_zeros",
    "holes",
    "concentrated",
    "one_per_block",
    "ramp_ties",
]


def _live(queries, width, seed):
    # Full rows, short rows (fewer than topk columns, fewer than topk
    # blocks), empty rows and ragged ends inside a block.
    g = torch.Generator().manual_seed(seed + 1)
    live = torch.randint(width // 2, width + 1, (queries,), generator=g)
    live[0] = width
    live[1 % queries] = 0
    live[2 % queries] = 300
    live[3 % queries] = 4100
    live[4 % queries] = 8 * 37 + 3
    return live.to(torch.int64)


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("topk", [512, 65, 1])
@pytest.mark.parametrize("width", [16384, 20000])
def test_two_level_equals_one_level_order(case, topk, width):
    """Same ids, order, boundary ties and lengths as one ordered select."""
    logits = _logits(case, 6, width, seed=width + topk)
    live = _live(6, width, seed=width)
    want = _ordered(logits, live, topk)
    have = _two_level(logits, live, topk)
    assert torch.equal(want[1], have[1])
    assert torch.equal(want[0], have[0])


@pytest.mark.parametrize("case", [c for c in _CASES if c != "holes"])
def test_two_level_selects_select_rows_torch_scores(case):
    """The scores picked equal select_rows_torch's (any equal-score ties)."""
    width, topk = 20000, 512
    logits = _logits(case, 6, width, seed=11)
    live = _live(6, width, seed=11)
    columns = torch.arange(width)
    filled = logits.masked_fill(columns[None, :] >= live[:, None], -torch.inf)
    rows, lens = _outputs(6, topk)
    gi.select_rows_torch(filled, None, live, topk, rows, lens)
    have_rows, have_lens = _two_level(logits, live, topk)
    assert torch.equal(lens, have_lens)
    for q in range(6):
        n = int(lens[q])
        want = filled[q, rows[q, :n].long()].sort().values
        have = filled[q, have_rows[q, :n].long()].sort().values
        assert torch.equal(want, have)


@pytest.mark.parametrize("case", _CASES)
def test_top_rows_lie_in_top_blocks(case):
    """The exactness argument, checked directly: every top-k column's block
    is among the row's top-k blocks by (maximum, lower block)."""
    width, topk = 16384, 512
    logits = _logits(case, 6, width, seed=5)
    live = _live(6, width, seed=5)
    rows, lens = _ordered(logits, live, topk)
    block_max, counts = gi.block_maxima_torch(logits, live)
    blocks, block_lens = _ordered(block_max, counts.long(), topk)
    for q in range(6):
        picked = set((rows[q, : int(lens[q])] // 8).tolist())
        kept = set(blocks[q, : int(block_lens[q])].tolist())
        assert picked <= kept


def test_block_maxima_are_logits_bit_for_bit():
    nan, inf = torch.nan, torch.inf
    logits = torch.tensor(
        [
            [-0.0, 0.0, -0.0, -0.0, -1.0, -inf, -inf, -inf]
            + [nan, 2.0, nan, -inf, -inf, -inf, -inf, -inf]
            + [-inf] * 8
            + [3.0, 9.0, 9.0, -0.0, 0.0, 1.0, 2.0, 3.0],
        ]
    )
    block_max, counts = gi.block_maxima_torch(logits, torch.tensor([29]))
    bits = block_max.view(torch.int32)
    assert bits[0, 0] == torch.tensor(0.0).view(torch.int32)  # +0.0 over -0.0
    assert block_max[0, 1] == 2.0  # NaN is unscored
    assert block_max[0, 2] == -inf
    # Column 29 and later are past the live width.
    assert block_max[0, 3] == 9.0
    assert int(counts[0]) == 4
    block_max, counts = gi.block_maxima_torch(logits, torch.tensor([26]))
    assert block_max[0, 3] == 9.0 and int(counts[0]) == 4
    block_max, counts = gi.block_maxima_torch(logits, torch.tensor([24]))
    assert int(counts[0]) == 3 and block_max[0, 3] == -inf


# --- The AMD adapter's dispatch, with torch scorers and selectors -----------


class _World:
    """Torch stand-ins for the scorer and selector callbacks over fixed logits.

    ``logits[q]`` is row q's logit of every logical column; the stand-ins
    honor each callback's contract (columns past the visible count and -1
    blocks -inf; the gfx950 selector's order).
    """

    def __init__(self, logits):
        self.logits = logits
        self.calls = []

    def rows(self, values):
        return values[:, 0, 0].long()

    def launch_logits(
        self, values, scales, w, cache_2d, table, visible, candidates, logits, chunk
    ):
        self.calls.append(("logits", values.shape[0], logits.shape[1]))
        full = self.logits[self.rows(values)]
        live = visible.long()
        if candidates is None:
            columns = torch.arange(logits.shape[1])
            logits.copy_(
                full[:, : logits.shape[1]].masked_fill(
                    columns[None, :] >= live[:, None], -torch.inf
                )
            )
        else:
            logits.copy_(gi._candidate_logits_torch(full, live, candidates))

    def launch_block_scores(
        self, values, scales, w, cache_2d, table, visible, block_max, block_count
    ):
        self.calls.append(("block_scores", values.shape[0], block_max.shape[1]))
        full = self.logits[self.rows(values)][:, : block_max.shape[1] * 8]
        live = visible.long().clamp(0, table.shape[1] * 64)
        maxima, counts = gi.block_maxima_torch(full, live)
        block_max.copy_(maxima)
        block_count.copy_(counts)

    def select_rows(self, logits, candidates, live, topk, row_out, row_lens):
        self.calls.append(("select", logits.shape[0], logits.shape[1]))
        gi.select_rows_ordered_torch(logits, candidates, live, topk, row_out, row_lens)

    def select_blocks(
        self, logits, visible, k, block_out, block_lens, *, visible_capacity
    ):
        # The index_block_select contract from the logits.
        live = visible.long().clamp(0, visible_capacity)
        block_max, counts = gi.block_maxima_torch(logits, live)
        self.select_blocks_from_maxima(
            block_max,
            counts,
            visible,
            k,
            block_out,
            block_lens,
            visible_capacity=visible_capacity,
        )

    def select_blocks_from_maxima(
        self, block_max, counts, visible, k, block_out, block_lens, *, visible_capacity
    ):
        self.calls.append(("block_select", block_max.shape[0], block_max.shape[1]))
        seen = visible.long().clamp(0, visible_capacity)
        latest = (seen - 1) // 8
        for q in range(block_max.shape[0]):
            if (
                seen[q] > 0
                and latest[q] < counts[q]
                and block_max[q, latest[q]] > -torch.inf
            ):
                block_max[q, latest[q]] = torch.inf
        take = min(int(k), block_max.shape[1])
        out = torch.full((block_max.shape[0], take), -1, dtype=torch.int32)
        gi.select_rows_ordered_torch(block_max, None, counts, take, out, block_lens)
        block_out.fill_(-1)
        block_out[:, :take].copy_(out)


def _run(
    world, logits, table, visible, topk, candidate_topk, metadata, chunk=256, **kw
):
    tokens = logits.shape[0]
    q = torch.zeros((tokens, 32, 128), dtype=torch.bfloat16)
    weights = torch.zeros((tokens, 32), dtype=torch.float32)
    cache = torch.zeros((4, 64, 68), dtype=torch.uint8)
    out = tuple(
        torch.full(shape, -7, dtype=torch.int32)
        for shape in ((tokens, topk), (tokens,), (tokens, candidate_topk), (tokens,))
    )
    kernels = dict(
        launch_logits=world.launch_logits,
        select_rows=world.select_rows,
        select_blocks=world.select_blocks,
        launch_block_scores=world.launch_block_scores,
        select_blocks_from_maxima=world.select_blocks_from_maxima,
    )
    kernels.update(kw)
    return gi.run_dsv41_csa2_index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        None,
        topk,
        candidate_topk,
        8,
        chunk,
        256,
        None,
        out,
        metadata,
        **kernels,
    )


@pytest.fixture
def cpu_pack(monkeypatch):
    # Packing is a Triton launch; the stand-in scorers read row ids instead.
    def pack(q, weights, zero=None):
        tokens = q.shape[0]
        values = torch.arange(tokens).view(tokens, 1, 1).expand(tokens, 32, 64)
        if zero is not None:
            zero.zero_()
        return values, torch.zeros((tokens, 32)), torch.zeros((tokens, 32))

    monkeypatch.setattr(gi, "_pack_index_q", pack)
    # The shared input validation requires device tensors; these are CPU's.
    monkeypatch.setattr(gi, "_index_topk_outputs", lambda *args: args[-1])


def _decode_rows(requests, per_request, pages, seed, case="gaussian"):
    tokens = requests * per_request
    width = pages * 64
    logits = _logits(case, tokens, width, seed)
    table = torch.arange(pages, dtype=torch.int32).repeat(tokens, 1)
    g = torch.Generator().manual_seed(seed)
    ends = torch.randint(1, width + 1, (requests,), generator=g)
    visible = (
        ends.repeat_interleave(per_request)
        - (per_request - 1)
        + torch.arange(tokens) % per_request
    ).clamp_min(0)
    visible[:per_request] = torch.arange(per_request) + 2000  # short request
    return logits, table, visible.to(torch.int32)


def _decode_metadata(table, visible, per_request):
    requests = (torch.arange(table.shape[0], device=table.device) // per_request).to(
        torch.int32
    )
    return dsv41.new_index_metadata(table, visible, requests, history_rows=None)


def _kinds(world):
    return [call[0] for call in world.calls]


@pytest.mark.parametrize("case", ["gaussian", "clustered", "bf16_relu_sums"])
@pytest.mark.parametrize(("topk", "candidate_topk"), [(512, 0), (512, 2048), (65, 17)])
def test_decode_full_takes_two_levels_with_one_level_ids(
    cpu_pack, monkeypatch, case, topk, candidate_topk
):
    logits, table, visible = _decode_rows(5, 6, 640, seed=3, case=case)
    metadata = _decode_metadata(table, visible, 6)
    one = _World(logits)
    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", "off")
    want = _run(one, logits, table, visible, topk, candidate_topk, metadata)
    assert "block_scores" not in _kinds(one)
    two = _World(logits)
    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", "decode")
    have = _run(two, logits, table, visible, topk, candidate_topk, metadata)
    # Block maxima over the capacity, top-k blocks, their rows rescored as
    # candidate columns, then the rows (and the source's candidate blocks).
    assert _kinds(two)[:4] == ["block_scores", "select", "logits", "select"]
    assert two.calls[0] == ("block_scores", 30, 640 * 8)
    assert two.calls[2] == ("logits", 30, topk * 8)
    assert ("block_select" in _kinds(two)) == bool(candidate_topk)
    for name, a, b in zip(("rows", "lens", "blocks", "block_lens"), want, have):
        assert torch.equal(a, b), name


def test_two_level_tiles_rows_within_the_budget(cpu_pack, monkeypatch):
    logits, table, visible = _decode_rows(4, 6, 512, seed=9)
    metadata = _decode_metadata(table, visible, 6)
    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", "off")
    want = _run(_World(logits), logits, table, visible, 512, 2048, metadata)
    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", "decode")
    # 4,096 block columns + 4,096 rescored columns a row: 10 rows a tile.
    monkeypatch.setattr(gi, "_LOGITS_BUDGET_BYTES", 10 * 8192 * 4)
    world = _World(logits)
    have = _run(world, logits, table, visible, 512, 2048, metadata)
    assert [c[1] for c in world.calls if c[0] == "block_scores"] == [10, 10, 4]
    for a, b in zip(want, have):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    ("mode", "metadata_kind", "pages", "expect"),
    [
        ("decode", "decode", 512, True),
        ("decode", None, 512, False),  # no metadata: not known to be decode
        ("decode", "prefill", 512, False),  # prefill history runs
        ("all", "prefill", 512, True),
        ("all", None, 512, True),
        ("off", "decode", 512, False),
        ("decode", "decode", 511, False),  # 32,704 columns: one level
        ("decode", "decode", 8192, True),  # the ratio-2 decode capacity
    ],
)
def test_two_level_dispatch(cpu_pack, monkeypatch, mode, metadata_kind, pages, expect):
    tokens = 12
    table = torch.zeros((tokens, pages), dtype=torch.int32)
    visible = torch.full((tokens,), 3000, dtype=torch.int32)
    logits = _logits("gaussian", tokens, pages * 64, seed=1)
    metadata = {
        "decode": _decode_metadata(table, visible, 6) if metadata_kind else None,
        "prefill": dsv41.new_index_metadata(
            table, visible, None, history_rows=(tokens,)
        ),
        None: None,
    }[metadata_kind]
    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", mode)
    world = _World(logits)
    _run(world, logits, table, visible, 512, 0, metadata)
    assert ("block_scores" in _kinds(world)) == expect


def test_reindex_and_one_level_scorers_keep_one_level(cpu_pack, monkeypatch):
    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", "all")
    logits, table, visible = _decode_rows(2, 6, 512, seed=4)
    metadata = _decode_metadata(table, visible, 6)
    # A scorer without block maxima (gfx1250) keeps one level.
    world = _World(logits)
    _run(world, logits, table, visible, 512, 0, metadata, launch_block_scores=None)
    assert "block_scores" not in _kinds(world)
    # Reindex scores only its candidate blocks.
    assert not gi._two_level_applies(
        "all", torch.zeros((1, 2048)), 1 << 20, 512, metadata, object()
    )


def test_two_level_mode_switch_names():
    assert gi._TWO_LEVEL_MODES == ("decode", "all", "off")
    assert gi._TWO_LEVEL_MODE in gi._TWO_LEVEL_MODES


def test_gfx950_registration_passes_block_scorers(monkeypatch):
    seen = {}

    def record(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(gluon_backend, "run_dsv41_csa2_index_topk", record)
    gluon_backend.gluon_dsv41_index_topk_gfx950()
    assert seen["launch_block_scores"] is gi.launch_gfx950_block_scores
    assert seen["select_blocks_from_maxima"] is gi.select_blocks_maxima_gfx950
    seen.clear()
    gluon_backend.gluon_dsv41_index_topk_gfx1250()
    assert "launch_block_scores" not in seen


def test_block_scores_grid():
    indexer = pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer"
    )
    # 83 requests x 6 verify rows in the 768-row bucket's 256-row chunks.
    assert indexer.block_scores_grid_gfx950(256, 524288) == (32, 32)
    assert indexer.block_scores_grid_gfx950(498, 1048576, 6) == (83, 13)
    assert indexer.block_scores_grid_gfx950(6, 1048576, 6) == (1, 1024)
    assert indexer.block_scores_grid_gfx950(6, 4096, 6) == (1, 16)


# --- gfx950 kernels (GPU) ----------------------------------------------------


def _gpu():
    from utils import is_cdna4

    if not torch.cuda.is_available() or not is_cdna4():
        pytest.skip("requires a gfx950 GPU")
    return torch.device("cuda:0")


def _gpu_decode_inputs(device, requests, per_request, width, capacity, seed, holes):
    """Request-major verify rows over capacity-wide tables.

    Each request reads ``width`` live rows through its own permutation of the
    cache pages; its rows see ``width - per_request + 1 .. width`` rows.
    ``holes`` marks some live pages invalid (-1), which score -inf.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    live_pages = (width + 63) // 64
    keys = torch.randn((live_pages * 64, 128), device=device, generator=g).to(
        torch.bfloat16
    )
    cache = torch.zeros((live_pages, 64, 68), dtype=torch.uint8, device=device)
    dsv41.cache_scatter(
        keys, cache, torch.arange(live_pages * 64, device=device), "index"
    )
    table = torch.zeros((requests, capacity // 64), dtype=torch.int32, device=device)
    for r in range(requests):
        table[r, :live_pages] = torch.randperm(
            live_pages, device=device, generator=g
        ).to(torch.int32)
        if holes:
            table[r, r % live_pages] = -1
    tokens = requests * per_request
    table = table.repeat_interleave(per_request, dim=0).contiguous()
    visible = (
        width - per_request + 1 + torch.arange(tokens, device=device) % per_request
    ).to(torch.int32)
    visible[:per_request] = torch.arange(per_request, device=device) + 700
    q = torch.randn((tokens, 32, 128), device=device, generator=g).to(torch.bfloat16)
    weights = torch.randn((tokens, 32), device=device, generator=g).to(torch.bfloat16)
    return q, weights, cache, table, visible


@pytest.mark.parametrize("rows_per_cta", [1, 6, 8])
@pytest.mark.parametrize(("per_request", "holes"), [(6, False), (2, True), (1, False)])
def test_block_scores_equal_logits_block_maxima(rows_per_cta, per_request, holes):
    """The walk's maxima are the per-row scorer's logits' maxima, bit for bit
    (windows of one, two and three requests; invalid pages)."""
    device = _gpu()
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer as k

    width, capacity = 40000, 1 << 17
    q, weights, cache, table, visible = _gpu_decode_inputs(
        device, 8, per_request, width, capacity, seed=per_request, holes=holes
    )
    values, scales, folded = gi._pack_index_q(q, weights.float())
    cache_2d = cache.flatten(1)
    logits = torch.full((q.shape[0], capacity), torch.nan, device=device)
    k.dsv41_index_logits_gfx950(
        values, scales, folded, cache_2d, table, visible, None, logits, 256
    )
    # NaN (unwritten) and columns past the visible count are unscored.
    want, counts = gi.block_maxima_torch(logits, visible)
    block_max = torch.full((q.shape[0], capacity // 8), torch.nan, device=device)
    block_count = torch.full((q.shape[0],), -7, dtype=torch.int32, device=device)
    k.dsv41_index_block_scores_gfx950(
        values,
        scales,
        folded,
        cache_2d,
        table,
        visible,
        block_max,
        block_count,
        rows_per_cta,
    )
    torch.cuda.synchronize()
    assert torch.equal(block_count, counts)
    for row in range(q.shape[0]):
        n = int(counts[row])
        assert torch.equal(
            block_max[row, :n].view(torch.int32), want[row, :n].view(torch.int32)
        ), row


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("candidate_topk", [0, 2048])
@pytest.mark.parametrize(("requests", "width"), [(4, 60000), (16, 120000), (32, 98304)])
def test_index_topk_two_level_equals_one_level(
    monkeypatch, graph, candidate_topk, requests, width
):
    """The served decode call (verify rows, decode metadata, 1M-column
    capacity): rows, lengths and candidate blocks equal the one-level path's."""
    device = _gpu()
    q, weights, cache, table, visible = _gpu_decode_inputs(
        device, requests, 6, width, 1 << 20, seed=requests, holes=False
    )
    metadata = _decode_metadata(table, visible, 6)
    tokens = q.shape[0]

    def run(out=None):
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
            tokens,
            256,
            None,
            out,
            "gluon",
            metadata,
        )

    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", "off")
    want = run()
    monkeypatch.setattr(gi, "_TWO_LEVEL_MODE", "decode")
    got = tuple(torch.full_like(x, -7) for x in want)
    if graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(got)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        for x in got:
            x.fill_(-7)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=stream):
            run(got)
        captured.replay()
    else:
        run(got)
    torch.cuda.synchronize()
    assert int(want[1].min()) == 512
    for name, a, b in zip(("rows", "lens", "blocks", "block_lens"), want, got):
        assert torch.equal(a, b), name
