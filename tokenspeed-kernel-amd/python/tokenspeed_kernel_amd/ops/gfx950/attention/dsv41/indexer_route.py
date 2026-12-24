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

"""Shape routes of the gfx950 DeepSeek V4.1 CSA2 indexer.

Two switches, one a phase, choose the indexer path of a call by its shape,
from crossovers measured on one MI355X over every shape a DEP8 rank sends
(the route grids gfx950-dsv41-dep8-indexer-route.json and
gfx950-dsv41-dep8-prefill-indexer-route.json): a path is taken only where it
was no slower than the one-level path (scorer + radix select) at every point
of the grid around it.

- ``TOKENSPEED_DSV41_INDEX_ROUTE=auto``: decode and verify calls (a page-table
  row a query). Under CUDA graphs the path is fixed per captured batch size,
  so the route sees the rows, the layer kind and the table width, never the
  live contexts (``decode_two_level``).
- ``TOKENSPEED_DSV41_PREFILL_ROUTE=auto``: prefill windows (one request's
  rows sharing a page-table row as wide as its history): the two-level
  selection (``prefill_two_level``; never for the candidate consumers) or,
  on the one-level path, the prefill32 scorer (``prefill_scorer32``) by rows
  and history keys.

Each takes ``auto`` or ``off`` (``0`` and the empty value are ``off``, the
one-level path of every call). Unset, a switch means what the caller's
``unset_defaults`` says, else ``off``: a DeepSeek V4.1 server resolves its own
(``v41_index_route_defaults`` in the runtime's V4.1 attention config: ``auto``
on gfx950 where the routes were measured, at a server's scope) and makes its
index calls inside ``unset_defaults``; kernel tests and benches keep ``off``.

The forcing switches (TOKENSPEED_DSV41_INDEX_TWO_LEVEL=1 and
TOKENSPEED_DSV41_PREFILL_TWO_LEVEL=1, read here by ``index_two_level_forced``
and ``prefill_two_level_forced``; TOKENSPEED_DSV41_PREFILL_SCORER=prefill32,
read by ``indexer_walk32.prefill32_enabled``) keep their meaning and take
precedence. Pure Python: no GPU needed to ask.
"""

from __future__ import annotations

import contextlib
import os

INDEX_ROUTE_ENV = "TOKENSPEED_DSV41_INDEX_ROUTE"
PREFILL_ROUTE_ENV = "TOKENSPEED_DSV41_PREFILL_ROUTE"
INDEX_TWO_LEVEL_ENV = "TOKENSPEED_DSV41_INDEX_TWO_LEVEL"
PREFILL_TWO_LEVEL_ENV = "TOKENSPEED_DSV41_PREFILL_TWO_LEVEL"
SHORT_ENV = "TOKENSPEED_DSV41_TWO_LEVEL_SHORT"
# The two-level path's short rows: a row of at most this many visible keys
# selects from token logits the walk writes for it (no block stage, no
# rescoring; vLLM's short-context mechanism, decided per row on the device).
# The fused select holds SHORT_MAX keys a row in registers, the candidate
# source's rows SOURCE_SHORT_MAX.
SHORT_MAX = 16384
SOURCE_SHORT_MAX = 8192
SHORT_DEFAULT = 16384

# Layer kinds as the route sees them.
DENSE = "dense"  # full scan, no candidate output (the ratio-2 layers)
SOURCE = "source"  # full scan that also emits candidate blocks
CONSUMER = "consumer"  # scores the source's candidate blocks only

# The one-level select splits a row over several programs when a call has at
# most 6 rows and wider rows (``_select_chunks``); there one request's 6
# decode rows cost more one-level than two-level at every context (source).
# A one-row prefill window (an unbroadcast table row) does not: the fused
# select's one workgroup a row is 1.08-1.29x the split select at 65k-1M keys.
_ONE_REQUEST_ROWS = 6
_SPLIT_SELECT_WIDTH = 65536
# Consumers: cand32 + the one-level select beats the one-level scorer from
# this many rows at every context (the cost is the candidate width's, 2,048
# blocks, not the context's).
CONSUMER_MIN_ROWS = 72
# Dense (ratio-2) decode calls take the two-level path from this many rows
# (74 requests of 6): against main's one-level path (the request-grouped
# scorer and block selects) at the DEP8 C=1024 served contexts, the
# two-level call was slower at 276 rows (46 requests: 231.9 -> 240.8 us,
# 1.038x) and faster at 444 and 516 (74 and 86 requests: 0.867x and 0.788x).
# Rows between were not measured, so they keep main's path.
DENSE_MIN_ROWS = 444


# What an unset switch means: "off" unless a caller's unset_defaults says
# otherwise for the calls it makes.
_UNSET = {INDEX_ROUTE_ENV: "off", PREFILL_ROUTE_ENV: "off"}
_VALUES = ("off", "auto", "0", "")


def _auto(name: str) -> bool:
    value = os.environ.get(name)
    if value is None:
        value = _UNSET[name]
    if value not in _VALUES:
        raise ValueError(f"{name} must be 'auto' or 'off', got {value!r}")
    return value == "auto"


@contextlib.contextmanager
def unset_defaults(index: str, prefill: str):
    """Within the block, an unset TOKENSPEED_DSV41_INDEX_ROUTE means ``index``
    and an unset TOKENSPEED_DSV41_PREFILL_ROUTE ``prefill`` (each ``auto`` or
    ``off``); a set variable keeps its own value. The previous meanings are
    restored on exit. A route is decided in Python when a call is made (or
    captured), so a graph captured inside the block keeps its decision."""
    for name, value in ((INDEX_ROUTE_ENV, index), (PREFILL_ROUTE_ENV, prefill)):
        if value not in ("off", "auto"):
            raise ValueError(f"{name}'s default must be 'auto' or 'off', got {value!r}")
    saved = dict(_UNSET)
    _UNSET[INDEX_ROUTE_ENV] = index
    _UNSET[PREFILL_ROUTE_ENV] = prefill
    try:
        yield
    finally:
        _UNSET.update(saved)


def index_two_level_forced() -> bool:
    """Whether TOKENSPEED_DSV41_INDEX_TWO_LEVEL=1 (read per call; any other
    value or unset: no) forces decode and verify calls onto the two-level
    path wherever it can serve them, ahead of ``index_route_auto``."""
    return os.environ.get(INDEX_TWO_LEVEL_ENV, "0") == "1"


def prefill_two_level_forced() -> bool:
    """Whether TOKENSPEED_DSV41_PREFILL_TWO_LEVEL=1 (read per call; any other
    value or unset: no) forces prefill windows onto the two-level path
    wherever it can serve them, ahead of ``prefill_route_auto``."""
    return os.environ.get(PREFILL_TWO_LEVEL_ENV, "0") == "1"


def index_route_auto() -> bool:
    """Whether TOKENSPEED_DSV41_INDEX_ROUTE is auto (decode and verify calls),
    set or, unset, by the caller's ``unset_defaults``."""
    return _auto(INDEX_ROUTE_ENV)


def prefill_route_auto() -> bool:
    """Whether TOKENSPEED_DSV41_PREFILL_ROUTE is auto (prefill windows), set
    or, unset, by the caller's ``unset_defaults``."""
    return _auto(PREFILL_ROUTE_ENV)


def two_level_short_keys(source: bool = False) -> int:
    """Visible keys up to which a row of the two-level path selects from the
    walk's token logits instead of its block maxima:
    TOKENSPEED_DSV41_TWO_LEVEL_SHORT (keys: 0 = off, a multiple of 4 up to
    SHORT_MAX; default SHORT_DEFAULT), for the candidate source (``source``)
    at most SOURCE_SHORT_MAX. One value a server: the kernels take it as a
    compile-time constant, so it does not follow a table's width (the token
    buffer does: min(keys, the table's keys) columns)."""
    value = os.environ.get(SHORT_ENV, "")
    keys = SHORT_DEFAULT if value == "" else int(value)
    if not 0 <= keys <= SHORT_MAX or keys % 4:
        raise ValueError(
            f"{SHORT_ENV} must be a multiple of 4 in 0 .. {SHORT_MAX}, got {value!r}"
        )
    if source:
        keys = min(keys, SOURCE_SHORT_MAX)
    return keys


def layer_kind(candidate_blocks, candidate_topk) -> str:
    if candidate_blocks is not None:
        return CONSUMER
    return SOURCE if int(candidate_topk or 0) > 0 else DENSE


def decode_two_level(kind: str, rows: int, columns: int, tile_rows: int) -> bool:
    """Whether a decode or verify call of ``rows`` rows (6 a request) over
    page tables ``columns`` keys wide takes the two-level path; ``tile_rows``
    is the one-level path's logits tile (``tiled_index_logit_rows(columns)``).

    - consumer: from CONSUMER_MIN_ROWS rows;
    - source: one request's 6 rows at a table wider than 65,536 keys, where
      the one-level select splits each row, or more rows than one one-level
      tile holds;
    - dense: from DENSE_MIN_ROWS rows, when the two-level path's short rows
      are on (``two_level_short_keys``): rows of up to 16,384 keys then
      select from the walk's token logits. Against the final build's
      one-level path that was no slower at 1-160 requests and contexts
      1k-1M; against main's it lost at 46 requests (DENSE_MIN_ROWS). Without
      the short rows it lost 1.2-1.6x at contexts up to 32k tokens, so:
      never.
    """
    rows = int(rows)
    if rows < 1:
        return False
    if kind == CONSUMER:
        return rows >= CONSUMER_MIN_ROWS
    if kind == SOURCE:
        return (
            rows == _ONE_REQUEST_ROWS and int(columns) > _SPLIT_SELECT_WIDTH
        ) or rows > int(tile_rows)
    return rows >= DENSE_MIN_ROWS and two_level_short_keys() >= SHORT_MAX


# Prefill windows: (fewest rows, fewest history keys) corners from which a
# path is taken; the grid's rows are powers of two, its keys follow the
# chunk's start (0 to 1,040,384 tokens).
_PREFILL_TWO_LEVEL = {
    DENSE: ((8, 262144), (16, 131072), (64, 65536), (2048, 49152)),
    SOURCE: ((8, 98304), (32, 49152), (64, 32768)),
}
# prefill32 instead of the qtile scorer on the one-level path (fewer rows
# split the history over too few workgroups).
_PREFILL32 = ((1024, 0), (512, 8192), (256, 16384), (128, 32768))


def _at_corner(rows: int, keys: int, corners) -> bool:
    return any(rows >= r and keys >= k for r, k in corners)


def prefill_two_level(kind: str, rows: int, keys: int) -> bool:
    """Whether a prefill window of ``rows`` rows whose table holds ``keys``
    compressed keys (its width) takes the two-level selection:

    - consumer: never. Its window keeps main's one-level path (cand32's
      scores and main's select inside the rows' best blocks), which was
      1.10-1.21x faster than the two-level selection at the DEP8 served
      8,192-row windows after 24,832-597,760 cached tokens;
    - dense: 8+ rows and 262,144+ keys, 16+ and 131,072+, 64+ and 65,536+, or
      2,048+ and 49,152+;
    - source: 8+ rows and 98,304+ keys, 32+ and 49,152+, or 64+ and 32,768+.
    """
    rows, keys = int(rows), int(keys)
    if rows < 1:
        return False
    if kind == CONSUMER:
        return False
    return _at_corner(rows, keys, _PREFILL_TWO_LEVEL[kind])


def prefill_scorer32(rows: int, keys: int) -> bool:
    """Whether the one-level path scores a prefill window's tile of ``rows``
    rows over ``keys`` columns with prefill32 instead of the qtile scorer:
    1,024+ rows, 512+ and 8,192+ keys, 256+ and 16,384+, or 128+ and 32,768+."""
    return _at_corner(int(rows), int(keys), _PREFILL32)
