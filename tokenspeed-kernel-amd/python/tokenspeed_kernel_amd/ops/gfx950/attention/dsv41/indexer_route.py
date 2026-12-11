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

"""Shape routes of the gfx950 DeepSeek V4.1 CSA2 indexer (opt-in).

``TOKENSPEED_DSV41_INDEX_ROUTE=auto`` (default off) chooses the indexer path
of a decode or verify call (a page-table row a query) by its shape, from
crossovers measured on one MI355X over every decode shape a DEP8 rank sends
(the route grid gfx950-dsv41-dep8-indexer-route.json): the two-level path is
taken only where it was no slower than the one-level path (scorer + radix
select) at every context of the grid. Under CUDA graphs the path is fixed per
captured batch size, so the route sees the rows, the layer kind and the
table width, never the live contexts (``decode_two_level``).

The forcing switch TOKENSPEED_DSV41_INDEX_TWO_LEVEL=1 keeps its meaning and
takes precedence. Pure Python: no GPU needed to ask.
"""

from __future__ import annotations

import os

INDEX_ROUTE_ENV = "TOKENSPEED_DSV41_INDEX_ROUTE"

# Layer kinds as the route sees them.
DENSE = "dense"  # full scan, no candidate output (the ratio-2 layers)
SOURCE = "source"  # full scan that also emits candidate blocks
CONSUMER = "consumer"  # scores the source's candidate blocks only

# The one-level select splits a row over several programs when a call has at
# most this many rows and wider rows (``_select_chunks``); there one request's
# decode rows cost more one-level than two-level at every context (source).
_SPLIT_SELECT_ROWS = 6
_SPLIT_SELECT_WIDTH = 65536
# Consumers: cand32 + the one-level select beats the one-level scorer from
# this many rows at every context (the cost is the candidate width's, 2,048
# blocks, not the context's).
CONSUMER_MIN_ROWS = 72


def _auto(name: str) -> bool:
    value = os.environ.get(name, "off")
    if value not in ("off", "auto", "0", ""):
        raise ValueError(f"{name} must be 'auto' or 'off', got {value!r}")
    return value == "auto"


def index_route_auto() -> bool:
    """Whether TOKENSPEED_DSV41_INDEX_ROUTE=auto (decode and verify calls)."""
    return _auto(INDEX_ROUTE_ENV)


def layer_kind(candidate_blocks, candidate_topk) -> str:
    if candidate_blocks is not None:
        return CONSUMER
    return SOURCE if int(candidate_topk or 0) > 0 else DENSE


def decode_two_level(kind: str, rows: int, columns: int, tile_rows: int) -> bool:
    """Whether a decode or verify call of ``rows`` rows (6 a request) over
    page tables ``columns`` keys wide takes the two-level path; ``tile_rows``
    is the one-level path's logits tile (``tiled_index_logit_rows(columns)``).

    - consumer: from CONSUMER_MIN_ROWS rows;
    - source: one request (at most 6 rows) at a table wider than 65,536 keys,
      where the one-level select splits each row, or more rows than one
      one-level tile holds;
    - dense: never. At 2-160 requests the two-level path is 1.2-1.6x the
      one-level one at contexts up to 16k tokens and wins only from about
      64k; a captured graph cannot tell them apart.
    """
    rows = int(rows)
    if rows < 1:
        return False
    if kind == CONSUMER:
        return rows >= CONSUMER_MIN_ROWS
    if kind == SOURCE:
        return (
            rows <= _SPLIT_SELECT_ROWS and int(columns) > _SPLIT_SELECT_WIDTH
        ) or rows > int(tile_rows)
    return False
