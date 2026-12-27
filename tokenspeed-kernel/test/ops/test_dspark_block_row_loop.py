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

"""The DSpark greedy block step's row loop (DSPARK_GREEDY_ROW_LOOP_REGIONS).

No device: the region table's verdicts, and both step kernels run by
Triton's interpreter on the CPU (TRITON_INTERPRET=1, in a child process,
since it must be set before Triton is imported) against each other: every
step's packed candidates and the block's tokens. The interpreter's BF16
``tl.dot`` does not reproduce the GPU's products (its keys carry biases near
1e10), so the FP32 reference is the GPU tests' (test_sampling_triton.py for
``main``'s kernel, test_dspark_block_row_loop_gfx950.py for the row loop);
here both kernels read the same interpreted bias, which checks the row
loop's addressing, masking, resolve and stores against ``main``'s.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from tokenspeed_kernel.ops.sampling.dspark_regions import (
    DSPARK_GREEDY_ROW_LOOP_REGIONS,
    MAX_ROW_BLOCKS,
    ROW_LOOP,
    ROW_LOOP_SWITCH,
    dspark_greedy_key,
    dspark_greedy_row_blocks,
)
from tokenspeed_kernel.regions import MAIN


def test_the_table_is_empty_so_main_runs_everywhere_by_default() -> None:
    table = DSPARK_GREEDY_ROW_LOOP_REGIONS
    assert table.rows == () and table.forced_impl == ROW_LOOP
    for platform in ("gfx950", "gfx942", "sm100"):
        for tp in (1, 2, 8):
            for rows in (1, 16, 17, 80, 96, 128, 129, 512, 4096):
                key = dspark_greedy_key(platform, tp, rows)
                assert table.lookup(key) == MAIN
                assert table.resolve(key, None) == MAIN
                assert table.resolve(key, False) == MAIN
                assert table.resolve(key, True) == ROW_LOOP
    assert list(table.boundary_probes()) == []


def test_the_switch_reads_unset_one_or_zero_only() -> None:
    table = DSPARK_GREEDY_ROW_LOOP_REGIONS
    assert table.switch == ROW_LOOP_SWITCH == "TOKENSPEED_DSPARK_GREEDY_ROW_LOOP"
    assert table.forced({}) is None
    assert table.forced({ROW_LOOP_SWITCH: ""}) is None
    assert table.forced({ROW_LOOP_SWITCH: "1"}) is True
    assert table.forced({ROW_LOOP_SWITCH: "0"}) is False
    with pytest.raises(ValueError):
        table.forced({ROW_LOOP_SWITCH: "on"})


@pytest.mark.parametrize(
    ("rows", "blocks"),
    (
        (0, 1),
        (1, 1),
        (16, 1),
        (17, 2),
        (80, 5),
        (93, 6),
        (128, 8),
        (129, 5),
        (256, 8),
        (257, 6),
    ),
)
def test_row_blocks_cover_the_step_in_the_fewest_even_programs(rows, blocks) -> None:
    assert dspark_greedy_row_blocks(rows) == blocks
    assert 1 <= blocks <= MAX_ROW_BLOCKS
    programs = -(-max(1, -(-rows // 16)) // blocks)
    assert programs * blocks * 16 >= rows


_INTERPRETED = r"""
import torch
from tokenspeed_kernel.ops.sampling.triton import dspark_block
from tokenspeed_kernel.ops.sampling.triton.dspark_block import (
    _region_row_blocks,
    dspark_block_candidate_tiles,
    dspark_block_greedy_resolve,
    dspark_block_greedy_step,
)

# The interpreter keeps a module-level tl.constexpr operand of a binary op as
# a constexpr (``_LOW32 - tensor``); the kernels read these globals at call
# time, so plain integers of the same values stand in for them here.
dspark_block._LOW32 = 0xFFFFFFFF
dspark_block._INT64_MIN = -(1 << 63)

# The table has no row: main's kernel unless the switch forces the row loop
# (never on NPU), and None (main) under 0 and unset.
expected_blocks = 5 if SWITCH == "1" else None
assert _region_row_blocks(80, 1, "cpu") == expected_blocks, SWITCH
assert _region_row_blocks(93, 8, "cpu") == (6 if SWITCH == "1" else None), SWITCH
assert _region_row_blocks(80, 1, "npu") is None


def run(base, anchors, embedding, projection, tp, row_blocks):
    rows, block, vocab = base.shape
    local = vocab // tp
    tiles = dspark_block_candidate_tiles(local)
    candidates = torch.empty(tp, rows, tiles, dtype=torch.int64)
    partials = torch.empty(tp, rows, tiles, dtype=torch.int64)
    out = torch.empty(rows, block, dtype=torch.int32)
    steps = []
    for step in range(block):
        for rank in range(tp):
            shard = slice(rank * local, (rank + 1) * local)
            dspark_block_greedy_step(
                base[:, :, shard].contiguous(), step, anchors, candidates, embedding,
                projection[shard].contiguous(), rank * local, local, partials[rank], out,
                row_blocks=row_blocks,
            )
        steps.append(partials.clone())
        candidates.copy_(partials)
    dspark_block_greedy_resolve(candidates, out, block - 1)
    return out, steps


for rows, block, vocab, tp, rank, seed in ((37, 3, 1024, 1, 64, 1), (20, 2, 1536, 2, 32, 2), (5, 2, 520, 1, 16, 3)):
    torch.manual_seed(seed)
    embedding = torch.randn(vocab, rank).to(torch.bfloat16)
    projection = torch.randn(vocab, rank).to(torch.bfloat16)
    base = torch.randn(rows, block, vocab) * 4
    anchors = torch.randint(0, vocab, (rows,), dtype=torch.int32)
    # main's kernel: row_blocks None with the switch read as 0 for this call.
    forced = dspark_block._ROW_LOOP_FORCED
    dspark_block._ROW_LOOP_FORCED = False
    main_out, main_steps = run(base, anchors, embedding, projection, tp, None)
    dspark_block._ROW_LOOP_FORCED = forced
    cases = [1, 2, 3, 8] + ([None] if SWITCH == "1" else [])
    for row_blocks in cases:
        # None under 1: the forced row loop at the region's row blocks.
        out, steps = run(base, anchors, embedding, projection, tp, row_blocks)
        assert torch.equal(out, main_out), (rows, row_blocks)
        # Every step's packed candidates, not only the winners, match main's.
        for a, b in zip(steps, main_steps):
            assert torch.equal(a, b), (rows, row_blocks)
print("ok")
"""


@pytest.mark.parametrize("switch", ["", "1", "0"])
def test_the_row_loop_writes_mains_candidates_under_the_interpreter(
    switch: str,
) -> None:
    environment = dict(os.environ, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1")
    environment[ROW_LOOP_SWITCH] = switch
    result = subprocess.run(
        [sys.executable, "-B", "-c", f"SWITCH = {switch!r}\n" + _INTERPRETED],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), (
        result.stdout + result.stderr
    )
