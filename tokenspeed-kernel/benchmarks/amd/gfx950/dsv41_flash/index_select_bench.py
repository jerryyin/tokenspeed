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

"""Time the DeepSeek V4.1 CSA2 row selector, one launch against the split one.

Standalone (not a JSON-suite case): the selector is a step inside the
``dsv41_index_topk`` operation, and this bench isolates it. Rows are the
decode shapes of one TP4 verify step (6 query rows a request, 1-4 requests)
over the full-scan widths of the ratio-2 and ratio-1 layers at a long
context and the candidate width of the candidate layers. Each case checks
the split select's ids and lengths equal the one-launch select's, then
replays each variant ``--launches`` times in a CUDA graph and reports the
median over ``--reps`` replays of the time a launch.

    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/index_select_bench.py
    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/index_select_bench.py \\
        --rows 6 24 --widths 60000 120000 --slices 0 4 8 15 16

``--capacity C`` runs the full-scan cases as decode does: each row is a
``C``-column page-table-capacity row (columns past the live width hold
garbage that must not be read) with ``--widths`` as int32 live widths.
``--shift``/``--scale`` set the scores to ``shift + scale * randn``; a
narrow range puts most keys in a few top-digit bins.

``--indexer`` times the whole ``dsv41_index_topk`` operation of one
full-scan layer instead (pack, score and select, the indexer time a layer):
``--rows`` verify rows (6 a request) over ``--capacity``-column page-table
rows with ``--widths`` live rows, each request through its own page
permutation, ``--candidate-topk`` source blocks (0: rows only). Variant
``tiled`` is a captured step under the eager 32 MiB logits budget (the path
before decode graphs scored in one tile), ``one-tile`` the captured default;
each case checks both give equal ids and lengths, and prints the logits
scratch of each.

    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/index_select_bench.py \\
        --indexer --rows 6 24 48 96 192 --widths 60000 120000 --capacity 1048576

``--shared-table`` gives every row one stride-0 page-table row, which the
adapter scores with the query-tile kernel: the cost of scoring rows that
share their keys together rather than one query a CTA.

``--compile-only`` compiles every selector variant for gfx950 without a GPU
(no device is touched) and prints each variant's LDS and register use.
"""

import argparse
import statistics

import torch

TOPK = 512
CANDIDATE_BLOCKS = 512


def _variants():
    """(name, pointer dtypes, constexprs) of every selector specialization."""
    base = dict(
        TOPK=TOPK,
        RADIX_BITS=11,
        NUM_WARPS=16,
        REGION=512,
        SEGMENT=256,
    )
    out = []
    for vec in (True, False):
        for cand in ("fp32", "i32", "i64"):
            for limits in ("fp32", "i32", "i64"):
                out.append(
                    (
                        f"one cand={cand} limits={limits} vec={vec}",
                        dict(candidates=cand, row_limits=limits, col_map="fp32"),
                        dict(
                            base,
                            HAS_CANDIDATES=cand != "fp32",
                            HAS_LIMITS=limits != "fp32",
                            SPLIT=False,
                            COL_MAP=False,
                            VEC=vec,
                        ),
                    )
                )
        for limits in ("fp32", "i32", "i64"):
            out.append(
                (
                    f"split limits={limits} vec={vec}",
                    dict(candidates="fp32", row_limits=limits, col_map="fp32"),
                    dict(
                        base,
                        HAS_CANDIDATES=False,
                        HAS_LIMITS=limits != "fp32",
                        SPLIT=True,
                        COL_MAP=False,
                        VEC=vec,
                    ),
                )
            )
        for cand in ("fp32", "i32", "i64"):
            out.append(
                (
                    f"merge cand={cand} vec={vec}",
                    dict(candidates=cand, row_limits="fp32", col_map="i32"),
                    dict(
                        base,
                        HAS_CANDIDATES=cand != "fp32",
                        HAS_LIMITS=False,
                        SPLIT=False,
                        COL_MAP=True,
                        VEC=vec,
                    ),
                )
            )
    return out


def compile_only() -> None:
    from tokenspeed_kernel_amd._triton import triton
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        gluon_dsv41_index_topk_select_gfx950 as kernel,
    )
    from tokenspeed_triton.backends.compiler import GPUTarget
    from tokenspeed_triton.experimental.gluon._runtime import GluonASTSource

    target = GPUTarget("hip", "gfx950", 64)
    names = kernel.arg_names
    for name, pointers, constexprs in _variants():
        signature = {}
        for arg in names:
            if arg in constexprs:
                signature[arg] = "constexpr"
            elif arg in pointers:
                signature[arg] = "*" + pointers[arg]
            elif arg in ("logits", "val_out"):
                signature[arg] = "*fp32"
            elif arg in ("row_out", "row_lens"):
                signature[arg] = "*i32"
            else:
                signature[arg] = "i32"
        src = GluonASTSource(kernel, signature, constexprs)
        compiled = triton.compile(
            src, target=target, options={"num_warps": constexprs["NUM_WARPS"]}
        )
        meta = compiled.metadata
        print(
            f"{name}: shared={meta.shared} B "
            f"amdgcn={len(compiled.asm['amdgcn'])} chars",
            flush=True,
        )


def _inputs(rows, width, candidates, levels, generator, shift=0.0, scale=1.0):
    logits = torch.randn(rows, width, device="cuda", generator=generator)
    if shift or scale != 1.0:
        logits = shift + scale * logits
    if levels:
        logits = (logits * levels).round()
    cand = None
    if candidates:
        cand = torch.stack(
            [
                torch.randperm(1 << 20, device="cuda", generator=generator)[
                    : width // 8
                ]
                for _ in range(rows)
            ]
        ).to(torch.int32)
    return logits, cand


def _time(fn, launches, reps):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(launches):
            fn()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / launches)
    return statistics.median(times), min(times), max(times)


def bench(args) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        launch_gluon_dsv41_index_topk_select_gfx950 as launch_one,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        launch_gluon_dsv41_index_topk_select_split_gfx950 as launch_split,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer import (
        split_select_slices_gfx950,
    )

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    cases = [(r, w, False) for r in args.rows for w in args.widths]
    cases += [(r, CANDIDATE_BLOCKS * 8, True) for r in args.rows]
    print(
        "rows width capacity candidates levels variant slices median_us min_us max_us"
    )
    for rows, width, candidates in cases:
        live = None
        if args.capacity and not candidates:
            if args.capacity < width:
                raise SystemExit(f"--capacity {args.capacity} < width {width}")
            live = torch.full((rows,), width, dtype=torch.int32, device="cuda")
            width = args.capacity
        logits, cand = _inputs(
            rows, width, candidates, args.levels, generator, args.shift, args.scale
        )
        if live is not None:
            # Past the live width a decode row holds stale data; NaN would be
            # skipped anyway, so use finite values that would win if read.
            cols = torch.arange(width, device="cuda")
            logits.masked_fill_(cols[None, :] >= live[:, None].long(), 1.0e30)
        expected = torch.empty(rows, TOPK, dtype=torch.int32, device="cuda")
        expected_lens = torch.empty(rows, dtype=torch.int32, device="cuda")
        launch_one(logits, cand, live, TOPK, expected, expected_lens)
        variants = [("one", 1, launch_one, {})]
        for slices in args.slices:
            chosen = split_select_slices_gfx950(rows, width) if slices == 0 else slices
            variants.append(("split", chosen, launch_split, {"slices": chosen}))
        for name, slices, launch, kwargs in variants:
            out = torch.empty_like(expected)
            lens = torch.empty_like(expected_lens)

            def fn(launch=launch, out=out, lens=lens, kwargs=kwargs):
                launch(logits, cand, live, TOPK, out, lens, **kwargs)

            fn()
            torch.cuda.synchronize()
            if not (torch.equal(out, expected) and torch.equal(lens, expected_lens)):
                raise SystemExit(
                    f"MISMATCH rows={rows} width={width} {name} slices={slices}"
                )
            median, low, high = _time(fn, args.launches, args.reps)
            print(
                f"{rows} {width if live is None else int(live[0])} {width} "
                f"{int(candidates)} {args.levels} {name} {slices} "
                f"{median:.2f} {low:.2f} {high:.2f}",
                flush=True,
            )


def _indexer_inputs(rows, width, capacity, generator, shared_table=False):
    from tokenspeed_kernel.ops.attention import dsv41

    live_pages = (width + 63) // 64
    keys = torch.randn((live_pages * 64, 128), device="cuda", generator=generator)
    cache = torch.zeros((live_pages, 64, 68), dtype=torch.uint8, device="cuda")
    dsv41.cache_scatter(
        keys.to(torch.bfloat16),
        cache,
        torch.arange(live_pages * 64, device="cuda"),
        "index",
    )
    requests = max(1, rows // 6)
    table = torch.zeros((requests, capacity // 64), dtype=torch.int32, device="cuda")
    for request in range(requests):
        table[request, :live_pages] = torch.randperm(
            live_pages, device="cuda", generator=generator
        ).to(torch.int32)
    if shared_table:
        # Every row reads request 0's page-table row through a stride-0 view,
        # which the adapter scores with the query-tile kernel (four queries a
        # CTA share each loaded key tile).
        table = table[:1].expand(rows, -1)
    else:
        table = table.repeat_interleave(6, dim=0)[:rows].contiguous()
    visible = (width - 5 + torch.arange(rows, device="cuda") % 6).to(torch.int32)
    q = torch.randn((rows, 32, 128), device="cuda", generator=generator)
    weights = torch.randn((rows, 32), device="cuda", generator=generator)
    return q.to(torch.bfloat16), weights.to(torch.bfloat16), cache, table, visible


def bench_indexer(args) -> None:
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer

    capacity = args.capacity or (1 << 20)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    default_budget = indexer._GRAPH_LOGITS_BUDGET_BYTES
    print(
        "rows width capacity candidate_topk variant query_tile "
        "logits_scratch_bytes median_us min_us max_us"
    )
    for rows in args.rows:
        for width in args.widths:
            if capacity < width:
                raise SystemExit(f"--capacity {capacity} < width {width}")
            q, weights, cache, table, visible = _indexer_inputs(
                rows, width, capacity, generator, args.shared_table
            )

            def run(out):
                return dsv41.index_topk(
                    q,
                    weights,
                    cache,
                    table,
                    visible,
                    None,
                    TOPK,
                    args.candidate_topk,
                    8,
                    rows,
                    256,
                    None,
                    out,
                    solution="gluon",
                )

            expected = run(None)
            results = {}
            for name, budget in (
                ("tiled", indexer._LOGITS_BUDGET_BYTES),
                ("one-tile", default_budget),
            ):
                indexer._GRAPH_LOGITS_BUDGET_BYTES = budget
                try:
                    out = tuple(torch.full_like(x, -7) for x in expected)
                    median, low, high = _time(
                        lambda out=out: run(out), args.launches, args.reps
                    )
                finally:
                    indexer._GRAPH_LOGITS_BUDGET_BYTES = default_budget
                results[name] = out
                tile = indexer._score_query_tile(
                    rows, capacity, max(budget, indexer._LOGITS_BUDGET_BYTES)
                )
                print(
                    f"{rows} {width} {capacity} {args.candidate_topk} {name} "
                    f"{tile} {tile * capacity * 4} {median:.2f} {low:.2f} {high:.2f}",
                    flush=True,
                )
            for name, out in results.items():
                if not all(torch.equal(a, b) for a, b in zip(expected, out)):
                    raise SystemExit(f"MISMATCH rows={rows} width={width} {name}")
            del q, weights, cache, table, visible, expected, results
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", default=[6, 12, 24, 48])
    parser.add_argument(
        "--widths", type=int, nargs="+", default=[8192, 30000, 60000, 120000, 300000]
    )
    parser.add_argument(
        "--slices",
        type=int,
        nargs="+",
        default=[0, 2, 4, 8, 16],
        help="split variants to time; 0 is the launcher's own choice",
    )
    parser.add_argument(
        "--levels", type=int, default=0, help="round logits*levels: many ties"
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=0,
        help="row capacity (columns); --widths become int32 live widths",
    )
    parser.add_argument(
        "--indexer",
        action="store_true",
        help="time the whole dsv41_index_topk layer, tiled vs one tile",
    )
    parser.add_argument(
        "--candidate-topk",
        type=int,
        default=0,
        help="--indexer: source candidate blocks to select (0: rows only)",
    )
    parser.add_argument(
        "--shared-table",
        action="store_true",
        help="--indexer: every row reads one stride-0 page-table row "
        "(the query-tile scorer): what scoring a request's rows together costs",
    )
    parser.add_argument("--shift", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--launches", type=int, default=20)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.compile_only:
        compile_only()
    elif args.indexer:
        bench_indexer(args)
    else:
        bench(args)


if __name__ == "__main__":
    main()
