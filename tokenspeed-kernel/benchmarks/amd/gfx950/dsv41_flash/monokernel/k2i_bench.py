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

"""Time the DeepSeek V4.1 K2i launch (``k2i.k2i_kernel``: an index source's
score and selection in one persistent launch) against the regular gfx950
index path it replaces, on one GPU (enablement numbers for iteration, not
claims).

Both sides start from the same post-RoPE index queries and run what
``dsv41.index_topk`` runs after them on gfx950: the regular side
``run_dsv41_csa2_index_topk`` with the gfx950 kernels (query pack, scorer,
two-launch split select, and on the candidate source the block maxima and
the block select), the K2i side ``run_dsv41_csa2_index_topk_k2i`` (one K2i
launch, the query pack its first stage). The index heads are replicated on every
rank, so the numbers hold at TP4 and TP2 alike.

Kinds (``--kinds``): ``full`` (layers 2, 8, 14: ratio 2, so a context of C
tokens holds C / 2 index rows), ``source`` (layer 20: ratio 1, the top 512
and the 2048 candidate blocks) and ``reindex`` (24-36: 2048 candidate blocks
a row). Inputs are the GPU test's (``test_deepseek_v41_k2i_gfx950.py``):
random MXFP4 index pages, one page table a request of 6 verify rows (1 row:
a decode step), visible rows ending at the context. ``--layers`` layers'
pages and queries rotate (8 by default: the step's index sources), both
sides replay as CUDA graphs, the K2i graph bumps the mailbox step before each
launch and a graph of the bumps alone is timed and subtracted, and layer 0's
selections (and blocks) of both sides are compared exactly before timing.

Run from the repository root under the host's GPU lease, for example:

    HIP_VISIBLE_DEVICES=0 python \\
        tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/k2i_bench.py \\
        --kinds full source reindex --contexts 110000 380000 --rows 1 6 12

The output is one JSON line per (kind, context, rows): median us per layer
of each side over ``--replays`` graph replays (each replay ``--layers``
calls), min and max beside it, ``k2i_minus_step_us``, ``regular_us`` and
``saving_us``; ``--trace`` adds one traced K2i launch's per-stage spans
(``k1_bench._stage_spans``; the traced build is a separate compile).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_TEST = Path(__file__).resolve().parents[5] / "test"
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(_TEST),
    str(_TEST / "amd" / "gfx950" / "ops" / "monokernel"),
]

RATIO = {"full": 2, "source": 1, "reindex": 1}


def _layer(kind: str, rows: int, context: int, seed: int) -> dict:
    import test_deepseek_v41_k2i_gfx950 as tk

    ratio = RATIO[kind]
    cache = tk._cache(context // ratio + 64, seed)
    table, visible = tk._tables(rows, cache, context, ratio, seed + 1)
    q, w = tk._queries(rows, seed + 2)
    candidates = tk._candidates(visible, seed + 3) if kind == "reindex" else None
    blocks = min(2048, table.shape[1] * 8) if kind == "source" else 0
    return {
        "inputs": (q, w, cache, table, visible, candidates),
        "blocks": blocks,
        "regular_out": tk._outputs(rows, blocks),
        "k2i_out": tk._outputs(rows, blocks),
    }


def bench(kind, rows, context, layers, replays, trace=False) -> dict:
    from k2_bench import _capture, _median_us, _spans, _summary
    from tokenspeed_kernel.ops.attention.dsv41._gluon.indexer import (
        launch_gfx950_logits,
        run_dsv41_csa2_index_topk,
        run_dsv41_csa2_index_topk_k2i,
        select_blocks_gfx950,
        select_rows_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2i

    ls = [_layer(kind, rows, context, 1000 * i + rows) for i in range(layers)]
    scratch = torch.zeros(k2i.scratch_pairs(), dtype=torch.int64, device="cuda")
    step = torch.full((1,), 1, dtype=torch.int32, device="cuda")

    def common(i):
        q, w, cache, table, visible, candidates = ls[i]["inputs"]
        blocks = ls[i]["blocks"]
        return (q, w, cache, table, visible, candidates, 512, blocks, 8, rows, 256)

    # The inputs' tables are one a request of 6 verify rows (a decode step
    # below 6 rows), so a Full layer scores a request's rows together.
    chain = 6 if rows % 6 == 0 else 1

    def launch(i, trace_buf=None):
        run_dsv41_csa2_index_topk_k2i(
            *common(i), None, ls[i]["k2i_out"], None, scratch, step, chain
        )

    def regular(i):
        run_dsv41_csa2_index_topk(
            *common(i),
            None,
            ls[i]["regular_out"],
            None,
            launch_logits=launch_gfx950_logits,
            select_rows=select_rows_gfx950,
            select_blocks=select_blocks_gfx950,
        )

    step.add_(1)
    launch(0)
    regular(0)
    torch.cuda.synchronize()
    equal = all(
        torch.equal(a, b) for a, b in zip(ls[0]["k2i_out"], ls[0]["regular_out"])
    )
    graphs = _capture(layers, step, launch, regular)
    us = {name: _median_us(g, replays) for name, g in graphs.items()}
    result = {
        "kind": kind,
        "context": context,
        "index_rows": context // RATIO[kind],
        "rows": rows,
        "layers": layers,
        "replays": replays,
        "selection_equal_layer0": equal,
        **_summary(us, layers),
    }
    result["k2i_minus_step_us"] = result.pop("k2_minus_step_us")
    if trace:
        q, w, cache, table, visible, candidates = ls[0]["inputs"]
        out = ls[0]["k2i_out"]
        cfg = k2i.config(
            rows,
            (
                candidates.shape[1] * 8
                if candidates is not None
                else table.shape[1] * 64
            ),
            candidates is not None,
            chain,
        )
        blocks = ls[0]["blocks"]
        plan = k2i.k2i_plan(rows, cfg["NS"], cfg["G"], cfg["T"], blocks > 0)

        def traced(buf):
            step.add_(1)
            k2i.launch_k2i(
                scratch,
                step,
                q,
                w,
                cache.flatten(1),
                table,
                visible,
                candidates,
                *out,
                min(2048, table.shape[1] * 8) if blocks else 0,
                trace_buf=buf,
                chain=chain,
            )

        result["k2i_stages"] = _spans(traced, plan, k2i.NUM_WARPS)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--kinds", nargs="+", default=["full", "source", "reindex"], choices=RATIO
    )
    parser.add_argument("--contexts", type=int, nargs="+", default=[110000, 380000])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 6, 12])
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    for kind in args.kinds:
        for context in args.contexts:
            for rows in args.rows:
                result = bench(
                    kind, rows, context, args.layers, args.replays, args.trace
                )
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
