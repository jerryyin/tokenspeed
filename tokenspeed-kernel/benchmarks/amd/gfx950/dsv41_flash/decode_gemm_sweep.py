# Copyright (c) 2026 LightSeek Foundation
# SPDX-License-Identifier: MIT
"""Sweep tile configs of the gfx950 MXFP8 decode GEMM at DeepSeek V4.1 shapes.

For each ``(N, K)`` weight shape of the ``--shapes`` layouts (``SHAPES``: one
decoder layer's decode GEMMs at TP2 or TP4) and row count, times the config
``_choose_config`` selects and candidate configs through the benchmark
harness's ``GraphTimer`` (graph replay; cold L2 = caches cleared before every
replay, warm = not), checks each candidate's output against the selected
config's (bit-exact count and max abs difference), and appends one JSON line
per (shape, rows, config) to ``--out``. Achieved bandwidth counts weight
values, weight scales, activation and output bytes once.

``--chain L`` instead times one graph of L launches over L distinct weight
copies (a decode step's layers), so weights stream from HBM as in serving
with no cache clear and no per-launch events; it reports time per launch.

A config is the kernel's 8-tuple ``(BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M,
WARPS_N, NUM_BUFFERS, SPLIT_K, NUM_XCDS)``; ``--configs`` takes a JSON list of
them in place of the generated candidates. A record has ``layout``,
``shape``, ``N``, ``K``, ``rows``, ``config``, ``selected`` (the config is
``_choose_config``'s), ``grid`` (programs), ``bitexact_frac`` and
``max_abs_diff_vs_selected``, then ``cold_us``/``cold_tbps`` (and with
``--warm`` ``warm_us``/``warm_tbps``), or with ``--chain`` ``chain``,
``chain_us``, ``chain_min_us``, ``chain_max_us`` and ``chain_tbps``. A config
whose launch or timing raises gives ``shape``, ``rows``, ``config`` and
``error`` only.

``--summarize FILE...`` reads records with both cold and warm times and, per
(layout, shape, M bucket), prints the selected config's and the best
candidate's times at the bucket's rows (``BUCKET_ROWS``) as a markdown
table, then the chosen config per bucket. The best candidate minimizes the
sum of cold and warm medians over those rows, the selected config winning
ties; ``--plan-shapes`` names shapes whose candidates must keep ``SPLIT_K`` 1
and ``BLOCK_K`` dividing ``K``.

Run from the repository root on a gfx950 GPU (under the host's GPU lease),
for example:

    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/decode_gemm_sweep.py \\
        --shapes tp2 --rows 6,12,24 --block-m 16,32 --buffers 2,4,6 --warm \\
        --out sweep.jsonl
    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/decode_gemm_sweep.py \\
        --summarize sweep.jsonl
    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/decode_gemm_sweep.py \\
        --shapes tp2 --only wo_b --rows 6,24 --chain 40 \\
        --configs '[[16,16,256,1,1,2,4,8]]' --out chain.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys

import torch
from tokenspeed_kernel.benchmark import GraphBenchmarkConfig, GraphTimer
from tokenspeed_kernel.benchmark.graph import PreparedInvocation
from tokenspeed_kernel_amd._triton import triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode as dec

HIDDEN = 5120
# (name, N, K) per layout; one decoder layer's decode GEMMs.
SHAPES = {
    "tp4": [
        ("qkv_a", 1792, 5120),
        ("wq_b", 8192, 1280),
        ("wo_b", 5120, 2048),
        ("shared_gate_up", 1152, 5120),
        ("shared_down", 5120, 576),
    ],
    "tp2": [
        ("qkv_a", 1792, 5120),
        ("wq_b", 16384, 1280),
        ("wo_b", 5120, 4096),
        ("shared_gate_up", 2304, 5120),
        ("shared_down", 5120, 1152),
    ],
}


def candidates(N: int, K: int, block_ms, splits, buffers, block_ks):
    out = []
    for bm, (bn, wm, wn), bk, nb, sk in itertools.product(
        block_ms,
        ((16, 1, 1), (32, 1, 2), (64, 1, 4), (32, 1, 1), (64, 1, 2)),
        block_ks,
        buffers,
        splits,
    ):
        k_tiles = triton.cdiv(K, bk)
        if k_tiles % sk or k_tiles // sk < nb - 1 or bn > N:
            continue
        out.append((bm, bn, bk, wm, wn, nb, sk, 8))
    return out


def operands(m, n, k, gen):
    a = (torch.randn((m, k), device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    b = (torch.randn((n, k), device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    a_s = torch.randint(
        120, 130, (m, k // 32), device="cuda", dtype=torch.uint8, generator=gen
    )
    b_s = torch.randint(
        118, 128, (n, k // 32), device="cuda", dtype=torch.uint8, generator=gen
    )
    return a, b, a_s, b_s


BUCKET_ROWS = {16: (6, 12), 32: (24,), 64: (48,), 128: (96,)}


def summarize(paths, constraints):
    """Per (layout, shape, M bucket): the selected config's and the best
    candidate's cold and warm times at the bucket's measured rows, choosing by
    the sum of cold and warm medians over those rows. ``constraints`` maps a
    shape name to required (BLOCK_K divides K, SPLIT_K == 1) for configs other
    code derives a plan from. Prints a markdown table and the table entries."""
    recs = [json.loads(line) for p in paths for line in open(p)]
    recs = [r for r in recs if "cold_us" in r and "warm_us" in r]
    keyed = {}
    for r in recs:
        keyed.setdefault((r["layout"], r["shape"], r["N"], r["K"]), []).append(r)
    print(
        "| layout | shape (N, K) | rows | selected config | sel cold us (TB/s) | sel warm us |"
        " best config | grid | best cold us (TB/s) | best warm us | bit-exact frac |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    entries = {}
    for (layout, shape, N, K), rs in sorted(keyed.items()):
        for bucket, rows in BUCKET_ROWS.items():
            by_cfg = {}
            for r in rs:
                if r["rows"] in rows:
                    by_cfg.setdefault(tuple(r["config"]), {})[r["rows"]] = r
            full = {c: v for c, v in by_cfg.items() if len(v) == len(rows)}
            if not full:
                continue
            sel = [c for c, v in full.items() if all(x["selected"] for x in v.values())]

            def ok(c):
                if shape in constraints:
                    return K % c[2] == 0 and c[6] == 1
                return True

            def score(c):
                return sum(v["cold_us"] + v["warm_us"] for v in full[c].values())

            best = min((c for c in full if ok(c)), key=score)
            if sel and score(sel[0]) <= score(best):
                best = sel[0]
            entries.setdefault((layout, N, K), {})[bucket] = best
            for row in rows:
                s = full[sel[0]][row] if sel else None
                b = full[best][row]
                print(
                    f"| {layout} | {shape} ({N}, {K}) | {row} | {list(sel[0]) if sel else '-'} | "
                    + (
                        f"{s['cold_us']:.1f} ({s['cold_tbps']:.2f}) | {s['warm_us']:.1f} | "
                        if s
                        else "- | - | "
                    )
                    + f"{list(best)} | {b['grid']} | {b['cold_us']:.1f} ({b['cold_tbps']:.2f}) | "
                    f"{b['warm_us']:.1f} | {b['bitexact_frac']:.4f} |"
                )
    for key, buckets in entries.items():
        print(key, {k: tuple(v) for k, v in buckets.items()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", nargs="*", help="summarize these JSONL files")
    ap.add_argument(
        "--plan-shapes",
        default="shared_down",
        help="shapes whose config must keep SPLIT_K 1 and BLOCK_K | K",
    )
    ap.add_argument("--shapes", default="tp2", help="tp2, tp4 or tp2,tp4")
    ap.add_argument("--only", default="", help="comma list of shape names")
    ap.add_argument("--rows", default="6,12,24,48,96")
    ap.add_argument("--block-m", default="16,32")
    ap.add_argument("--splits", default="1,2,4,5,8")
    ap.add_argument("--buffers", default="3,6")
    ap.add_argument("--block-k", default="128,256")
    ap.add_argument("--blocks", type=int, default=20, help="measurement blocks")
    ap.add_argument("--configs", default="", help="JSON list of explicit configs")
    ap.add_argument("--warm", action="store_true", help="also time warm L2")
    ap.add_argument(
        "--chain",
        type=int,
        default=0,
        help="instead time one graph of this many launches over as many distinct "
        "weight copies (a decode step's layers: the weights stream from HBM as in "
        "serving, with no cache clear or per-launch events); report per launch",
    )
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize, set(filter(None, args.plan_shapes.split(","))))
        return 0
    if not args.out:
        ap.error("--out is required unless --summarize is given")
    rows_list = [int(r) for r in args.rows.split(",")]
    only = set(filter(None, args.only.split(",")))
    timer = GraphTimer(
        GraphBenchmarkConfig(eager_warmup_iterations=3, replay_warmup_iterations=3)
    )
    counters = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(42)
    with open(args.out, "a") as fh:
        for layout in args.shapes.split(","):
            for name, N, K in SHAPES[layout]:
                if only and name not in only:
                    continue
                if args.configs:
                    cands = [tuple(c) for c in json.loads(args.configs)]
                else:
                    cands = candidates(
                        N,
                        K,
                        [int(x) for x in args.block_m.split(",")],
                        [int(x) for x in args.splits.split(",")],
                        [int(x) for x in args.buffers.split(",")],
                        [int(x) for x in args.block_k.split(",")],
                    )
                for rows in rows_list:
                    a, b, a_s, b_s = operands(rows, N, K, gen)
                    c = torch.empty((rows, N), device="cuda", dtype=torch.bfloat16)
                    selected = dec._choose_config(rows, N, K)
                    ref = dec._launch(a, b, a_s, b_s, c.clone(), selected, counters)
                    torch.cuda.synchronize()
                    nbytes = N * K + N * K // 32 + rows * K * 33 // 32 + rows * N * 2
                    copies = [(b, b_s)] + [
                        (torch.empty_like(b).copy_(b), b_s.clone())
                        for _ in range(max(0, args.chain - 1))
                    ]
                    configs = [selected] + [x for x in cands if x != selected]
                    for cfg in configs:
                        out = torch.empty_like(c)

                        def run(cfg=cfg, out=out):
                            dec._launch(a, b, a_s, b_s, out, cfg, counters)

                        def chain(cfg=cfg, out=out):
                            for wb, ws in copies:
                                dec._launch(a, wb, a_s, ws, out, cfg, counters)

                        try:
                            run()
                            torch.cuda.synchronize()
                            same = int(
                                (out.view(torch.int16) == ref.view(torch.int16)).sum()
                            )
                            maxdiff = float((out.float() - ref.float()).abs().max())
                            rec = {
                                "layout": layout,
                                "shape": name,
                                "N": N,
                                "K": K,
                                "rows": rows,
                                "config": list(cfg),
                                "selected": cfg == selected,
                                "grid": triton.cdiv(rows, cfg[0])
                                * triton.cdiv(N, cfg[1])
                                * cfg[6],
                                "bitexact_frac": same / out.numel(),
                                "max_abs_diff_vs_selected": maxdiff,
                            }
                            if args.chain:
                                m = timer.measure(
                                    PreparedInvocation(invoke=chain),
                                    cold_cache=False,
                                    measurement_blocks=args.blocks,
                                )
                                rec["chain"] = args.chain
                                rec["chain_us"] = m.median_us / args.chain
                                rec["chain_min_us"] = m.min_us / args.chain
                                rec["chain_max_us"] = m.max_us / args.chain
                                rec["chain_tbps"] = (
                                    nbytes / (rec["chain_us"] * 1e-6) / 1e12
                                )
                            for mode in (
                                ()
                                if args.chain
                                else ("cold", "warm") if args.warm else ("cold",)
                            ):
                                m = timer.measure(
                                    PreparedInvocation(invoke=run),
                                    cold_cache=mode == "cold",
                                    measurement_blocks=args.blocks,
                                )
                                rec[f"{mode}_us"] = m.median_us
                                rec[f"{mode}_tbps"] = (
                                    nbytes / (m.median_us * 1e-6) / 1e12
                                )
                        except Exception as error:  # noqa: BLE001
                            rec = {
                                "shape": name,
                                "rows": rows,
                                "config": list(cfg),
                                "error": repr(error)[:300],
                            }
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
