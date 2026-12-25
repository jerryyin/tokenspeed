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

"""Shape routes of the gfx950 DeepSeek V4.1 CSA2 indexer, and where they run.

The port (the walk32 walk, the two-level selection and the prefill32 scorer)
runs by default exactly in the region it was measured faster than ``main``'s
one-level path (scorer + radix select) in, a region table
(``tokenspeed_kernel.regions``) per call kind:

- ``PREFILL_INDEX_REGIONS``: prefill windows (one request's rows sharing a
  page-table row as wide as its history), keyed by the window's rows and the
  tokens cached before it. Its forcing switch
  TOKENSPEED_DSV41_PREFILL_INDEX (read once, at import): unset the table, ``1``
  the port for every window, ``0`` main's path for every window. Where the
  port runs, the corners below choose between its two paths
  (``prefill_two_level``, else ``prefill_scorer32`` on the one-level path).
- ``DECODE_INDEX_REGIONS``: decode and verify calls (a page-table row a
  query), keyed by the rows a call launches and the tokens its decode tables
  hold. Under CUDA graphs the path is fixed per captured batch size, so the
  key and the kind floors (``decode_two_level``) see the rows, the layer
  kind and the table width, never the live contexts. Its forcing switch
  TOKENSPEED_DSV41_DECODE_INDEX (read once, at import): unset the table,
  ``1`` the port (its kind floors) for every call, ``0`` main's path.

A table's key needs the call's server: its platform, model, KV-parallel
layout, attention heads a rank, the tokens its decode tables hold and the
compression ratio of each layer kind's tables. A DeepSeek V4.1 server makes its index calls inside ``server_scope``
(``dsv41.index_route_defaults``); outside one (kernel tests and benches) an
unset switch means main's path.

The forcing switch TOKENSPEED_DSV41_INDEX_TWO_LEVEL=1 (read here by
``index_two_level_forced``) keeps its meaning and takes precedence. Pure
Python: no GPU needed to ask.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, replace

from tokenspeed_kernel.regions import (
    MAIN,
    RegionKey,
    RegionRow,
    RegionTable,
    Span,
    read_force_switch,
)

DECODE_INDEX_ENV = "TOKENSPEED_DSV41_DECODE_INDEX"
PREFILL_INDEX_ENV = "TOKENSPEED_DSV41_PREFILL_INDEX"
INDEX_TWO_LEVEL_ENV = "TOKENSPEED_DSV41_INDEX_TWO_LEVEL"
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

# The implementation a region table names for the port.
PORT = "port"
_PLATFORM = "gfx950"
_MODEL = "deepseek_v41"
_HEADS = Span(64, 64)

# Prefill windows: the port where Part 2 timed it faster than main's path
# (r2-kref "Prefill indexer", r2c-kdecide 1.1), keyed by the layer kind (in
# the layout), the window's rows and the tokens cached before it. A window
# that only the port's corners would route but no row covers keeps main's
# path until it is timed.
_PREFILL_EVIDENCE = (
    "r2-kref Prefill indexer, r2c-kdecide 1.1: 8,192-row windows after "
    "24,832 / 67,328 / 133,376 / 238,080 cached tokens (P1) 150,661 -> "
    "75,124 us, 0.499 [0.497, 0.503]; after 597,760 (P3) 159,727 -> 59,120 us, "
    "0.370; screen pidx-a2 x1.0169"
)
PREFILL_INDEX_REGIONS = RegionTable(
    name="dsv41-prefill-indexer",
    switch=PREFILL_INDEX_ENV,
    rows=(
        RegionRow(
            PORT,
            _PLATFORM,
            _MODEL,
            f"kvp1/{DENSE}",
            heads=_HEADS,
            rows=Span(8192, 8192),
            context=Span(24832, 597760),
            evidence=_PREFILL_EVIDENCE
            + "; full-csa2 at 597,760 cached 30,862 -> 10,395 us",
        ),
        RegionRow(
            PORT,
            _PLATFORM,
            _MODEL,
            f"kvp1/{SOURCE}",
            heads=_HEADS,
            rows=Span(8192, 8192),
            context=Span(24832, 597760),
            evidence=_PREFILL_EVIDENCE
            + "; full-candidates-csa1 at 597,760 cached 61,370 -> 21,552 us",
        ),
        RegionRow(
            MAIN,
            _PLATFORM,
            _MODEL,
            f"kvp1/{CONSUMER}",
            heads=_HEADS,
            evidence=(
                "r2-kref Prefill indexer: routed consumers were 1.10-1.21x "
                "slower (1,403 -> 1,680 us at 133,376 cached); 5332621c keeps "
                "them on main's path: P1 1,362.77 / 1,522.41, 1,391.81 / "
                "1,678.57, 1,402.93 / 1,680.11, 1,403.39 / 1,543.83 us "
                "(main / routed)"
            ),
        ),
    ),
)
# The forcing switch, read once: a window's path never follows a variable
# changed after import.
PREFILL_FORCED = read_force_switch(PREFILL_INDEX_ENV)


# Decode and verify calls: the port (its kind floors choose two-level or
# main's path inside) where Part 2 timed a step's indexer calls faster than
# main's (r2-kref "Decode indexer", r2c-kdecide 1.1), keyed by the rows a call
# launches (a captured graph's padded rows) and the tokens its decode tables
# hold (a --max-model-len of 1,048,513-1,048,576 tokens: 8,192 ratio-2 and
# 16,384 ratio-1 pages, the only widths timed).
DECODE_INDEX_REGIONS = RegionTable(
    name="dsv41-decode-indexer",
    switch=DECODE_INDEX_ENV,
    rows=(
        RegionRow(
            PORT,
            _PLATFORM,
            _MODEL,
            "kvp1",
            heads=_HEADS,
            rows=Span(276, 570),
            context=Span(1048576, 1048576),
            evidence=(
                "r2-kref Decode indexer, r2c-kdecide 1.1 (a step of 3 dense + 1 "
                "source + 4 consumer calls at the served contexts): p10 276 rows "
                "1,594.5 -> 1,554.2 us, 0.975 [0.962, 0.992]; p50 444 rows "
                "2,438.0 -> 2,127.2 us, 0.873 [0.865, 0.877]; p90 516 rows "
                "3,055.3 -> 2,419.1 us, 0.792 [0.780, 0.798]; served graphs "
                "replay 426 / 492 / 570 rows"
            ),
        ),
    ),
)
# The forcing switch, read once: a captured graph and its replays agree.
DECODE_FORCED = read_force_switch(DECODE_INDEX_ENV)


@dataclass(frozen=True)
class IndexScope:
    """A server's part of the region keys: ``base`` holds its platform, model,
    layout (``kvp<N>``, its KV parallelism), attention heads a rank and, as
    its context, the tokens its decode tables hold;
    ``ratios`` the compression ratio of each layer kind's tables
    ((kind, ratio) pairs; a kind without one has no key)."""

    base: RegionKey
    ratios: tuple[tuple[str, int], ...] = ()

    def ratio(self, kind: str) -> int:
        return dict(self.ratios).get(kind, 0)


_SCOPE: IndexScope | None = None


@contextlib.contextmanager
def server_scope(base: RegionKey, ratios=()):
    """Within the block, index calls are a server's: the region tables key them
    on ``base`` and ``ratios`` (``IndexScope``). The previous scope is
    restored on exit. A route is decided in Python when a call is made (or
    captured), so a graph captured inside the block keeps its decision."""
    global _SCOPE
    saved = _SCOPE
    _SCOPE = IndexScope(base, tuple((str(k), int(r)) for k, r in ratios))
    try:
        yield
    finally:
        _SCOPE = saved


def current_scope() -> IndexScope | None:
    """The server scope index calls are made in, or None."""
    return _SCOPE


def prefill_key(kind: str, rows: int, keys: int) -> RegionKey | None:
    """The region key of a prefill window of ``rows`` rows whose table holds
    ``keys`` compressed keys (its width; the history rounded up to a page):
    the server's key with the layer kind in its layout, the rows and the
    tokens cached before the window (``keys`` times the kind's ratio, less the
    rows). None outside a server scope or for a kind without a ratio."""
    scope = _SCOPE
    ratio = 0 if scope is None else scope.ratio(kind)
    if not ratio:
        return None
    rows = int(rows)
    return replace(
        scope.base,
        layout=f"{scope.base.layout}/{kind}",
        rows=rows,
        context=max(0, int(keys) * ratio - rows),
    )


def prefill_port(kind: str, rows: int, keys: int) -> bool:
    """Whether a prefill window runs the port (the corners then choose its
    path): ``PREFILL_INDEX_REGIONS`` at the window's key under the forcing
    switch; without a key, only when the switch is ``1``."""
    key = prefill_key(kind, rows, keys)
    if key is None:
        return PREFILL_FORCED is True
    return PREFILL_INDEX_REGIONS.resolve(key, PREFILL_FORCED) == PORT


def decode_key(kind: str, rows: int, keys: int) -> RegionKey | None:
    """The region key of a decode or verify call of ``rows`` launched rows
    over page tables ``keys`` compressed keys wide: the server's key with the
    rows and, as its context, the tokens the server's decode tables hold
    (a narrower table, ``keys`` times the kind's ratio, keys its own: a
    window packed into per-row tables). None outside a server scope or for a
    kind without a ratio."""
    scope = _SCOPE
    ratio = 0 if scope is None else scope.ratio(kind)
    if not ratio:
        return None
    return replace(
        scope.base,
        rows=int(rows),
        context=min(int(keys) * ratio, scope.base.context),
    )


def decode_port(kind: str, rows: int, keys: int) -> bool:
    """Whether a decode or verify call runs the port (its kind floors then
    choose two-level or main's path): ``DECODE_INDEX_REGIONS`` at the call's
    key under the forcing switch; without a key, only when the switch is
    ``1``."""
    key = decode_key(kind, rows, keys)
    if key is None:
        return DECODE_FORCED is True
    return DECODE_INDEX_REGIONS.resolve(key, DECODE_FORCED) == PORT


def index_two_level_forced() -> bool:
    """Whether TOKENSPEED_DSV41_INDEX_TWO_LEVEL=1 (read per call; any other
    value or unset: no) forces decode and verify calls onto the two-level
    path wherever it can serve them, ahead of ``decode_port``."""
    return os.environ.get(INDEX_TWO_LEVEL_ENV, "0") == "1"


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
    page tables ``columns`` keys wide takes the two-level path where the port
    runs (``decode_port``); ``tile_rows``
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
    compressed keys (its width) takes the two-level selection where the port
    runs (``prefill_port``):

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
    rows over ``keys`` columns with prefill32 instead of the qtile scorer
    where the port runs (``prefill_port``):
    1,024+ rows, 512+ and 8,192+ keys, 256+ and 16,384+, or 128+ and 32,768+."""
    return _at_corner(int(rows), int(keys), _PREFILL32)
