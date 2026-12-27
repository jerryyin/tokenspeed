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

"""The DSpark greedy block step's row loop on gfx950 (DSPARK_GREEDY_ROW_LOOP_REGIONS).

``test_row_loop_compiles_without_spills`` compiles both step kernels for
gfx950 at DeepSeek V4.1's head (Markov rank 256, a 129,280-token shard of
505 tiles) and needs no device: run it by node on the CPU. The parity tests
launch on the GPU at the served shapes and repeat each configuration, so a
kernel trace of the file (``prof.sh trace``) times ``main``'s
``_block_step_kernel`` against ``_block_step_rows_kernel`` by launched rows.
"""

from __future__ import annotations

import re

import pytest
import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.sampling.dspark_regions import dspark_greedy_row_blocks
from tokenspeed_kernel.ops.sampling.triton import dspark_block

_VOCAB = 129280
_RANK = 256
_BLOCK = 5


def _compile(fn, constexprs, num_warps):
    pointers = {
        "base_ptr": "*fp32",
        "anchor_ptr": "*i32",
        "candidates_ptr": "*i64",
        "previous_out_ptr": "*i32",
        "embedding_ptr": "*bf16",
        "projection_ptr": "*bf16",
        "partials_ptr": "*i64",
    }
    signature = {n: "i32" for n in fn.arg_names if n not in constexprs}
    signature.update(pointers)
    signature.update({n: "constexpr" for n in constexprs})
    attrs = {(fn.arg_names.index(n),): [["tt.divisibility", 16]] for n in pointers}
    source = triton.compiler.ASTSource(
        fn=fn, signature=signature, constexprs=constexprs, attrs=attrs
    )
    compiled = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": num_warps},
    )
    asm = compiled.asm["amdgcn"]

    def fact(pattern):
        return int(re.search(pattern, asm).group(1))

    return {
        "vgprs": fact(r"; NumVgprs: (\d+)"),
        "agprs": fact(r"; NumAgprs: (\d+)"),
        "occupancy": fact(r"; Occupancy: (\d+)"),
        "scratch": fact(r"; ScratchSize: (\d+)"),
        "spills": fact(r"\.vgpr_spill_count:\s+(\d+)"),
        "mfma": len(re.findall(r"\bv_mfma_\w+", asm)),
    }


@pytest.mark.parametrize("resolve", [False, True])
@pytest.mark.parametrize("warps", [4, 8])
def test_row_loop_compiles_without_spills(resolve: bool, warps: int) -> None:
    tiles = dspark_block.dspark_block_candidate_tiles(_VOCAB)
    constexprs = {
        "RANK": _RANK,
        "RANK_PAD": _RANK,
        "ROWS": dspark_block._ROWS,
        "BLOCK_V": dspark_block._BLOCK_V,
        "SUB_V": dspark_block._SUB_V,
        "TP": 1,
        "TP_PAD": 1,
        "N_TILES": tiles,
        "N_TILES_PAD": triton.next_power_of_2(tiles),
        "RESOLVE_PREVIOUS": resolve,
    }
    main = _compile(dspark_block._block_step_kernel, constexprs, 4)
    loop = _compile(dspark_block._block_step_rows_kernel, constexprs, warps)
    print(f"resolve={resolve} main(4 warps)={main} row_loop({warps} warps)={loop}")
    assert main["mfma"] > 0 and loop["mfma"] > 0
    assert loop["spills"] == 0 and loop["scratch"] == 0, loop


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires a gfx950 GPU")
    from utils import is_cdna4

    if not is_cdna4():
        pytest.skip("gfx950 required")
    return "cuda"


def _step_all(base, anchors, embedding, projection, row_blocks, warps):
    rows = base.shape[0]
    tiles = dspark_block.dspark_block_candidate_tiles(base.shape[-1])
    candidates = torch.empty(1, rows, tiles, dtype=torch.int64, device=base.device)
    partials = torch.empty(rows, tiles, dtype=torch.int64, device=base.device)
    out = torch.empty(rows, _BLOCK, dtype=torch.int32, device=base.device)
    steps = []
    for step in range(_BLOCK):
        dspark_block.dspark_block_greedy_step(
            base, step, anchors, candidates, embedding, projection, 0,
            base.shape[-1], partials, out, row_blocks=row_blocks, row_loop_warps=warps,
        )  # fmt: skip
        steps.append(partials.clone())
        candidates[0].copy_(partials)
    dspark_block.dspark_block_greedy_resolve(candidates, out, _BLOCK - 1)
    return out, steps


@pytest.mark.parametrize("rows", [16, 48, 64, 80, 96, 112, 128, 160, 256])
def test_row_loop_matches_main_at_the_served_head(rows: int) -> None:
    """Both kernels at DeepSeek V4.1's head shard (attention TP 1), every
    step's candidates equal; the row loop at the region's row blocks and at
    2 and 4, eight and four warps; each run 20 times for a kernel trace."""
    from tokenspeed_kernel.numerics.torch.sampling import torch_dspark_block_greedy

    device = _gpu()
    generator = torch.Generator(device=device).manual_seed(rows)
    embedding = torch.randn(_VOCAB, _RANK, device=device, generator=generator).to(
        torch.bfloat16
    )
    projection = torch.randn(_VOCAB, _RANK, device=device, generator=generator).to(
        torch.bfloat16
    )
    base = torch.randn(rows, _BLOCK, _VOCAB, device=device, generator=generator) * 4
    anchors = torch.randint(
        0, _VOCAB, (rows,), device=device, dtype=torch.int32, generator=generator
    )
    expected = torch_dspark_block_greedy(base, anchors, embedding, projection)
    main_out, main_steps = _step_all(base, anchors, embedding, projection, None, 8)
    assert torch.equal(main_out.long(), expected)
    variants = {
        (dspark_greedy_row_blocks(rows), 8),
        (dspark_greedy_row_blocks(rows), 4),
        (2, 8),
        (4, 8),
    }
    for _ in range(20):
        _step_all(base, anchors, embedding, projection, None, 8)
        for row_blocks, warps in sorted(variants):
            out, steps = _step_all(
                base, anchors, embedding, projection, row_blocks, warps
            )
            assert torch.equal(out, main_out), (rows, row_blocks, warps)
            for a, b in zip(steps, main_steps):
                assert torch.equal(a, b), (rows, row_blocks, warps)
    torch.cuda.synchronize()
