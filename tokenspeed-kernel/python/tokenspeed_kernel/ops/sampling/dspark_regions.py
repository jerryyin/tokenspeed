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

"""Where the DSpark greedy block step reads its Markov projection tile once
for several row blocks (one region table).

``main``'s ``_block_step_kernel`` gives every (vocabulary tile, 16-row block)
pair its own program, so each 16 rows of a step read this rank's whole BF16
Markov projection again (129,280 x 256 values, 66 MB, at DeepSeek V4.1's
vocabulary). r2-n3 (dsv41-mi355-dep8-catch-up-vllm round 2) read the launch's
time off r2-trace's traced start at DEP8 C=1024 by launched row blocks: 39.6,
51.8, 63.3, 72.2 and 83.7 us at 3-7 blocks (about 6.5 us plus 11.0 us a
block). ``ROW_LOOP`` (``_block_step_rows_kernel``) keeps both 128-column
halves of a program's tile in registers and loops over ``row_blocks`` row
blocks with the same 16-row dot, keys and in-kernel resolve, so the
candidates it writes are the ones ``main``'s kernel writes.

The table is committed with no rows: ``main`` everywhere until a screen
times the row loop faster at launched rows and a row with its evidence is
added. The key's ``rows`` are the step's launched rows (a captured graph's
padded rows), ``layout`` the head's shard count (``tp1`` under attention
data parallelism). The forcing switch ``TOKENSPEED_DSPARK_GREEDY_ROW_LOOP``
is read once at import: unset, the table decides; ``1``, the row loop
wherever its kernel can run (BLOCK_V = 2 x SUB_V, every platform but NPU);
``0``, ``main`` everywhere.
"""

from __future__ import annotations

from tokenspeed_kernel.regions import (
    MAIN,
    RegionKey,
    RegionRow,
    RegionTable,
    Span,
)

__all__ = [
    "DSPARK_GREEDY_ROW_LOOP_REGIONS",
    "MAX_ROW_BLOCKS",
    "ROW_LOOP",
    "ROW_LOOP_SWITCH",
    "dspark_greedy_key",
    "dspark_greedy_row_blocks",
]

MODEL = "*"
ROW_LOOP = "row_loop"
ROW_LOOP_SWITCH = "TOKENSPEED_DSPARK_GREEDY_ROW_LOOP"
# Rows a program of the row loop covers at most (8 blocks of 16 rows): the
# whole step of a DEP8 C=1024 rank (about 80 launched rows) in one program
# a vocabulary tile.
MAX_ROW_BLOCKS = 8
_ROWS = 16

# (platform, layout, launched rows) of each row: none yet (off by default).
_ROW_LOOP_ROWS: tuple[tuple[str, str, Span], ...] = ()
_ROW_LOOP_EVIDENCE = ""

DSPARK_GREEDY_ROW_LOOP_REGIONS = RegionTable(
    name="dspark-greedy-row-loop",
    switch=ROW_LOOP_SWITCH,
    rows=tuple(
        RegionRow(
            ROW_LOOP,
            platform,
            MODEL,
            layout,
            rows=rows,
            evidence=_ROW_LOOP_EVIDENCE,
        )
        for platform, layout, rows in _ROW_LOOP_ROWS
    ),
    forced_impl=ROW_LOOP,
)


def dspark_greedy_key(platform: str, tp_size: int, rows: int) -> RegionKey:
    """The table's key for one greedy block step: the platform tag
    (``tokenspeed_kernel.regions.platform_tag``), the head's shard count and
    the step's launched rows."""
    return RegionKey(platform=platform, model=MODEL, layout=f"tp{tp_size}", rows=rows)


def dspark_greedy_row_blocks(rows: int, max_blocks: int = MAX_ROW_BLOCKS) -> int:
    """Row blocks one program of the row loop covers at ``rows`` launched rows:
    every block of the step up to ``max_blocks``, then the fewest programs a
    tile that keep each at most ``max_blocks`` blocks, spread evenly."""
    if rows < 0 or max_blocks < 1:
        raise ValueError(
            f"rows {rows} and max_blocks {max_blocks} must be >= 0 and >= 1"
        )
    blocks = max(1, -(-rows // _ROWS))
    programs = -(-blocks // max_blocks)
    return -(-blocks // programs)


def _check() -> None:
    # The table only adds the row loop; MAIN is never a row's implementation.
    assert MAIN not in DSPARK_GREEDY_ROW_LOOP_REGIONS.implementations


_check()
