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

"""Time the DeepSeek V4.1 K1 launch of an SWA layer (``deepseek_v41/k1.py``:
mHC seam + attention front) against the regular gfx950 kernels it replaces,
on one GPU (one rank's shapes: TP4 by default, ``--world 2`` TP2's 32 heads).

The regular chain is the one ``test_deepseek_v41_front_gfx950.py`` checks
the launch against, kernel by kernel on one stream: ``mhc_post`` ->
``mhc_apply_pre_quantize_fp8`` -> ``mhc_mixes`` -> the ``wq_a_wkv`` decode
GEMM -> ``rmsnorm_quantize_fp8_group32`` -> the ``wq_b`` decode GEMM ->
``rope_pad_query`` -> ``swa_rope_scatter``. (Serving runs ``mhc_mixes`` on an
aux stream, so this chain is the serialized cost, not the step's critical
path.)

``--layers`` layers' weights rotate (each launch reads its own copy, so the
weights stream from HBM rather than from the MALL), and every launch of a
graph is one layer. Both sides replay as CUDA graphs; the K1 graph bumps the
mailbox step before each launch, and a graph of the bumps alone is timed and
subtracted. Before timing, layer 0's outputs of both sides are compared
bit for bit (the K1 launch must still equal the regular chain).

Run from the repository root under the host's GPU lease, for example:

    HIP_VISIBLE_DEVICES=4 python \\
        tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/k1_bench.py \\
        --rows 6 48 --layers 16 --replays 50
    HIP_VISIBLE_DEVICES=6 python \\
        tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/k1_bench.py \\
        --world 2 --rows 6 12 24 48 --layers 16 --replays 50

K1 has no cross-rank traffic (wq_a_wkv is replicated), so a TP rank's K1 is
one GPU's: ``--world W`` only sets the rank's heads (64 / W; ``--heads`` sets
them directly).

The output is one JSON line per row count: median us per layer of each side
over ``--replays`` graph replays (each replay ``--layers`` launches), with the
min and max beside it. ``--trace`` adds one traced launch's per-stage spans
(``trace.py`` stamps; the traced build is a separate compile).
"""

from __future__ import annotations

import argparse
import json

import torch
from tokenspeed_kernel.ops.attention.dsv41 import rope_pad_query, swa_rope_scatter
from tokenspeed_kernel.ops.quantization import rmsnorm_quantize_fp8_group32
from tokenspeed_kernel.ops.residual import (
    mhc_apply_pre_quantize_fp8,
    mhc_mixes,
    mhc_post,
)
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front, k1, seam
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
    HEAD_DIM,
    HIDDEN,
    KV_PAGE_ROWS,
    Q_RANK,
    SWA_RECORD_BYTES,
)

EPS = 1e-20  # the checkpoint's rms_norm_eps
HC_EPS = 1e-6  # hc_eps
SINKHORN_ITERS = 20  # hc_sinkhorn_iters
PAGES = 16
POSITIONS = 4096
POINTS = ("start", "ready", "computed", "end")
TICK_US = 0.01  # s_memrealtime period (trace.TICK_NS)


def _fp8(shape, scale, g):
    return (
        (torch.randn(*shape, generator=g) * scale)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )


def _layer(rows: int, heads: int, seed: int) -> dict:
    """One layer's random inputs, weights and SWA cache (the test's
    distributions)."""
    g = torch.Generator().manual_seed(seed)
    comb = torch.rand(rows, 4, 4, generator=g) + 1e-6
    for _ in range(20):
        comb = comb / comb.sum(-1, keepdim=True)
        comb = comb / comb.sum(-2, keepdim=True)
    n_q = heads * HEAD_DIM
    angles = torch.rand(POSITIONS, 32, generator=g, dtype=torch.float64) * 6.3
    slots = torch.randperm((PAGES - 1) * KV_PAGE_ROWS, generator=g)[:rows]
    t = {
        "x": torch.randn(rows, HIDDEN, generator=g).bfloat16(),
        "residual": (torch.randn(rows, 4, HIDDEN, generator=g) * 4).bfloat16(),
        "post": 2 * torch.sigmoid(torch.randn(rows, 4, generator=g)),
        "comb": comb,
        "pre": torch.sigmoid(torch.randn(rows, 4, generator=g)) + 1e-6,
        "weight": (1 + 0.1 * torch.randn(HIDDEN, generator=g)).bfloat16(),
        "hc_fn": torch.randn(24, 4 * HIDDEN, generator=g) * 0.01,
        "hc_scale": 0.5 + torch.rand(3, generator=g),
        "hc_base": torch.randn(24, generator=g) * 0.5,
        "wqkv": _fp8((front.QKV_N, HIDDEN), 32.0, g),
        "wqkv_scales": torch.randint(
            110, 118, (front.QKV_N, HIDDEN // 32), generator=g
        ).to(torch.uint8),
        "wq_b": _fp8((n_q, Q_RANK), 32.0, g),
        "wq_b_scales": torch.randint(110, 118, (n_q, Q_RANK // 32), generator=g).to(
            torch.uint8
        ),
        "q_norm_w": (1 + 0.1 * torch.randn(Q_RANK, generator=g)).bfloat16(),
        "kv_norm_w": (1 + 0.1 * torch.randn(HEAD_DIM, generator=g)).bfloat16(),
        "cos_sin": torch.cat((angles.cos(), angles.sin()), dim=1).float(),
        "positions": torch.randint(0, POSITIONS, (rows,), generator=g),
        "slots": slots + KV_PAGE_ROWS,
        "cache": torch.randint(
            0, 256, (PAGES, KV_PAGE_ROWS, SWA_RECORD_BYTES), generator=g
        ).to(torch.uint8),
    }
    t = {k: v.cuda().contiguous() for k, v in t.items()}
    t["ref_cache"] = t["cache"].clone()
    return t


def _gemm(a, a_scales, w, w_scales, counters):
    return launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        w,
        a_scales,
        w_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=None,
    )


def _regular(t: dict, heads: int, counters) -> tuple:
    """The regular kernels K1 replaces, on one stream."""
    settled = mhc_post(t["x"], t["residual"], t["post"].unsqueeze(-1), t["comb"])
    _, codes, scales = mhc_apply_pre_quantize_fp8(settled, t["pre"], t["weight"], EPS)
    mhc_mixes(
        settled, t["hc_fn"], t["hc_scale"], t["hc_base"], EPS, HC_EPS, SINKHORN_ITERS
    )
    qkv = _gemm(codes, scales, t["wqkv"], t["wqkv_scales"], counters)
    qr, swa = qkv.split((Q_RANK, HEAD_DIM), dim=-1)
    qr, q_codes, q_scales = rmsnorm_quantize_fp8_group32(
        qr,
        t["q_norm_w"],
        EPS,
        scale_layout="canonical",
        override=None,
        solution="triton",
    )
    q = _gemm(q_codes, q_scales, t["wq_b"], t["wq_b_scales"], counters)
    q = rope_pad_query(
        q.unflatten(-1, (heads, HEAD_DIM)), t["positions"], t["cos_sin"], None
    )
    swa_rope_scatter(
        swa,
        t["positions"],
        t["cos_sin"],
        t["ref_cache"],
        t["slots"],
        "swa",
        None,
        t["kv_norm_w"],
        EPS,
    )
    return qr, q


def _k1_operands(t: dict, rows: int) -> tuple:
    dev = "cuda"
    b = {
        "res_out": torch.empty_like(t["residual"]),
        "lin": torch.empty_like(t["x"]),
        "normed": torch.empty_like(t["x"]),
        "codes": torch.empty(rows, HIDDEN, dtype=torch.float8_e4m3fn, device=dev),
        "scales": torch.empty(rows, HIDDEN // 32, dtype=torch.uint8, device=dev),
        "projection": torch.empty(int(seam.MIX_SPLITS), rows, 24, device=dev),
        "square_sum": torch.empty(int(seam.MIX_SPLITS), rows, device=dev),
        "mixes": [torch.empty(rows, n, device=dev) for n in (4, 4, 16)],
        "partial": torch.empty(front.qkv_splits(rows), rows, front.QKV_N, device=dev),
        "qr": torch.empty(rows, Q_RANK, dtype=torch.bfloat16, device=dev),
        "q_codes": torch.empty(rows, Q_RANK, dtype=torch.float8_e4m3fn, device=dev),
        "q_scales": torch.empty(rows, Q_RANK // 32, dtype=torch.uint8, device=dev),
        "q_out": torch.zeros(
            rows, k1.HEADS_PADDED, HEAD_DIM, dtype=torch.bfloat16, device=dev
        ),
    }
    seam_ops = (
        *(t["x"], t["residual"], t["post"], t["comb"], t["pre"], t["weight"]),
        *(b["res_out"], b["lin"], b["normed"], b["codes"], b["scales"]),
        *(t["hc_fn"], t["hc_scale"], t["hc_base"], b["projection"], b["square_sum"]),
        *b["mixes"],
    )
    ops = (
        *(b["codes"], b["scales"], t["wqkv"], t["wqkv_scales"], b["partial"]),
        *(t["q_norm_w"], b["qr"], b["q_codes"], b["q_scales"], t["kv_norm_w"]),
        *(t["positions"], t["cos_sin"], t["cache"].view(PAGES, -1), t["slots"]),
        *(t["wq_b"], t["wq_b_scales"], b["q_out"]),
    )
    return seam_ops, ops, b


def _median_us(graph, replays: int) -> dict:
    graph.replay()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    for i in range(replays):
        start[i].record()
        graph.replay()
        end[i].record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in zip(start, end))
    return {"median": 1e3 * ms[len(ms) // 2], "min": 1e3 * ms[0], "max": 1e3 * ms[-1]}


def _stage_spans(t: torch.Tensor, names: list[str]) -> dict:
    """Per stage and point, the first and last wave's time (us from the
    launch's first stamp) of one traced launch."""
    t = t.double()
    base = t[t > 0].min()
    spans = {}
    for i, name in enumerate(names):
        cells = {}
        for pt, label in enumerate(POINTS):
            v = t[:, 4 * i + pt, :]
            v = v[v > 0]
            if v.numel():
                cells[label] = [
                    round((v.min() - base).item() * TICK_US, 2),
                    round((v.max() - base).item() * TICK_US, 2),
                ]
        spans[name] = cells
    return spans


def bench(
    rows: int,
    heads: int,
    layers: int,
    replays: int,
    trace: bool = False,
    trace_out: str | None = None,
) -> dict:
    plan = k1.k1_plan(rows, heads)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    step = torch.full((1,), 1, dtype=torch.int32, device="cuda")
    counters = torch.zeros(
        max(
            1,
            gluon_mm_mxfp8_decode_num_counters_gfx950(rows, heads * HEAD_DIM, Q_RANK),
            gluon_mm_mxfp8_decode_num_counters_gfx950(rows, front.QKV_N, HIDDEN),
        ),
        dtype=torch.int32,
        device="cuda",
    )
    ts = [_layer(rows, heads, 7000 + 100 * rows + i) for i in range(layers)]
    k1_ops = [_k1_operands(t, rows) for t in ts]

    def launch(i: int, trace_buf=None) -> None:
        seam_ops, ops, _ = k1_ops[i]
        k1.k1_kernel[(plan.grid,)](
            scratch,
            step,
            seam_ops,
            ops,
            PAGES,
            ts[i]["cache"].stride(0),
            trace_buf,
            plan.key,
            EPS,
            HC_EPS,
            SINKHORN_ITERS,
            front.qkv_splits(rows),
            k1.HEADS_PADDED,
            num_warps=front.NUM_WARPS,
            **extern_compile_options(),
        )

    # Warm (compile) both sides and check layer 0's bits.
    step.add_(1)
    launch(0)
    qr, q = _regular(ts[0], heads, counters)
    torch.cuda.synchronize()
    b = k1_ops[0][2]
    equal = (
        torch.equal(b["qr"], qr)
        and torch.equal(b["q_out"], q)
        and torch.equal(ts[0]["cache"], ts[0]["ref_cache"])
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with torch.cuda.stream(stream):
        for i in range(layers):  # warm on the side stream before capture
            step.add_(1)
            launch(i)
            _regular(ts[i], heads, counters)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for i in range(layers):
                step.add_(1)
                launch(i)
        graphs["k1"] = g
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for i in range(layers):
                step.add_(1)
        graphs["step"] = g
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for i in range(layers):
                _regular(ts[i], heads, counters)
        graphs["regular"] = g
    torch.cuda.synchronize()
    us = {name: _median_us(g, replays) for name, g in graphs.items()}
    per = {name: {k: v / layers for k, v in d.items()} for name, d in us.items()}
    k1_us = per["k1"]["median"] - per["step"]["median"]
    stages = None
    if trace:
        buf = torch.zeros(
            plan.grid, 128, front.NUM_WARPS, dtype=torch.int64, device="cuda"
        )
        step.add_(1)
        launch(0, buf)
        torch.cuda.synchronize()
        names = [s.name for s in plan.stages]
        stages = _stage_spans(buf.cpu(), names)
        if trace_out:
            torch.save({"t": buf.cpu(), "names": names}, f"{trace_out}.{rows}")
    return {
        "rows": rows,
        "heads": heads,
        "layers": layers,
        "replays": replays,
        "bits_equal_layer0": equal,
        "us_per_layer": per,
        "k1_minus_step_us": k1_us,
        "regular_us": per["regular"]["median"],
        "saving_us": per["regular"]["median"] - k1_us,
        "trace_us": stages,
    }


def bench_heads(heads: int | None, world: int | None) -> int:
    """A rank's query heads from ``--heads`` / ``--world`` (16 when neither
    is given); both must agree."""
    if world is not None:
        if heads is not None and heads != 64 // world:
            raise SystemExit(f"--heads {heads} is not TP{world}'s {64 // world}")
        return 64 // world
    return 16 if heads is None else heads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=int, nargs="+", default=[6, 48])
    parser.add_argument(
        "--heads", type=int, default=None, help="query heads a rank (default 16)"
    )
    parser.add_argument(
        "--world",
        type=int,
        choices=(2, 4),
        default=None,
        help="the rank's TP: its heads are 64 / world (TP2: 32)",
    )
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="also run one traced launch and report each stage's first and "
        "last wave start / ready / computed / end (us)",
    )
    parser.add_argument(
        "--trace-out",
        help="with --trace, save the raw trace ([CTA, 4 x stage, wave] ticks) "
        "and the stage names to PREFIX.<rows> (torch.save)",
    )
    args = parser.parse_args()
    heads = bench_heads(args.heads, args.world)
    for rows in args.rows:
        result = bench(
            rows, heads, args.layers, args.replays, args.trace, args.trace_out
        )
        result["world"] = 64 // heads
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
