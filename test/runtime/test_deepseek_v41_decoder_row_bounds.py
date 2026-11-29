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


"""The rank-identical CED row bounds against the decoder view's real rows.

Attention DP sizes the CED stage's expert collectives by
``decoder_row_bounds`` of the round's gathered DP metadata instead of
exchanging every rank's real decoder rows over a host group. These checks
build each rank's real decoder view with the backend's own
``_build_decoder_view`` and pin that the bound never falls below it, equals it
where the gathered metadata determines it, and is the same list on every rank.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.specific import (
    deepseek_v41 as backend_v41,
)
from tokenspeed.runtime.models.deepseek_v41 import decoder_row_bounds

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

WINDOW = 128
DECODE_ROWS = 6


def _real_decoder_rows(extends, decodes):
    """Rows of the real decoder view for one rank's round.

    ``extends`` is ``[(chunk_tokens, completes_prompt)]``; ``decodes`` the
    decode requests (``DECODE_ROWS`` rows each).
    """
    spans = []
    offset = 0
    for request, (count, _) in enumerate(extends):
        spans.append(backend_v41.V41PrefillSpan(request, offset, 0, count, 0))
        offset += count
    total = offset + decodes * DECODE_ROWS
    positions = torch.arange(total, dtype=torch.int64)
    meta = backend_v41.V41Metadata(
        {},
        positions,
        torch.zeros(total, dtype=torch.int64),
        torch.zeros(len(extends) + decodes, dtype=torch.int64),
        torch.zeros(len(extends) + decodes, dtype=torch.int64),
        len(extends),
        torch.zeros(total, dtype=torch.int64),
        None,
        None,
        SimpleNamespace(window=lambda begin, end: None),
        None,
    )
    owner = SimpleNamespace(
        forward_prefill_metadata=SimpleNamespace(positions=positions[:offset]),
        _prefill_spans=spans,
        _upload_int64=lambda values: torch.tensor(values, dtype=torch.int64),
        query_metadata=lambda mode: meta,
    )
    view = backend_v41.DeepseekV41AttentionBackend._build_decoder_view(
        owner, meta, [done for _, done in extends], WINDOW, ForwardMode.MIXED
    )
    rows = int(view.metadata.positions.numel())
    return rows, total


# Per-rank rounds: (extends [(tokens, completes)], decode requests).
IDLE = ([], 0)
DECODING = ([], 3)
CASES = {
    "one_idle_one_prefilling": [IDLE, ([(300, True)], 0)],
    "one_decoding_one_prefilling": [DECODING, ([(127, True), (129, True)], 0)],
    "both_prefilling": [([(256, True)], 0), ([(40, True), (1000, False)], 0)],
    "mixed_rounds": [([(128, True)], 2), ([(255, True)], 5)],
    "extends_near_128k": [
        ([(127, True), (128, True), (129, True)], 0),
        ([(128 * 3 - 1, True), (128 * 2 + 1, True)], 1),
    ],
    "open_chunks_only": [([(2048, False)], 0), ([(4096, False), (1, False)], 0)],
    "short_prompts": [([(1, True), (2, True), (3, True)], 0), ([(5, True)], 4)],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_bound_covers_the_exchanged_counts_on_every_rank(case):
    ranks = CASES[case]
    exchanged = []  # what the gloo exchange used to return
    tokens, bs, decodes = [], [], []
    for extends, num_decodes in ranks:
        rows, total = _real_decoder_rows(extends, num_decodes)
        exchanged.append(rows)
        tokens.append(total)
        bs.append(len(extends) + num_decodes)
        decodes.append(num_decodes)
    bounds = [
        decoder_row_bounds(
            list(tokens),
            list(bs),
            list(decodes),
            window=WINDOW,
            decode_rows=DECODE_ROWS,
        )
        for _ in ranks
    ]
    # Every rank computes the same list from the same gathered rows.
    assert all(bound == bounds[0] for bound in bounds)
    bound = bounds[0]
    assert all(b >= real for b, real in zip(bound, exchanged, strict=True))
    assert all(b <= t for b, t in zip(bound, tokens, strict=True))
    for (extends, num_decodes), b, real in zip(ranks, bound, exchanged, strict=True):
        # Exact whenever every extend completes and keeps a whole window or
        # its whole chunk, and on idle and decode-only ranks.
        if all(done and (count >= WINDOW or len(extends) == 1) for count, done in extends):
            assert b == real, (case, extends, num_decodes, b, real)


def test_bound_falls_back_to_tokens_without_request_counts():
    assert decoder_row_bounds(
        [9, 0, 7], None, None, window=WINDOW, decode_rows=DECODE_ROWS
    ) == [9, 0, 7]
