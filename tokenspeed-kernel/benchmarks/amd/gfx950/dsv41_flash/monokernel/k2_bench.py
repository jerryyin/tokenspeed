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

"""Time the DeepSeek V4.1 K2 launches against the regular gfx950 kernels
they replace, at TP4 (``--part attn``: and TP2) (enablement numbers for
iteration, not claims).

``--part shared`` (one GPU): the shared-expert launch (``k2.shared_kernel``)
against the regular decode shared expert, ``mm(quant="mxfp8")`` gate/up ->
``silu_and_mul_quantize_fp8_group32`` -> ``mm(quant="mxfp8")`` down.

``--part attn`` (``--world`` GPUs, one process a GPU, the TP group): the
chained launch ``k2.attn_wo_kernel`` with the in-kernel attention all-reduce
and the FFN mHC seam (``attn_wo_plan(world, ffn_seam=True)``) against the
regular chain on one stream (``--world 4``: TP4's per-rank shapes;
``--world 2``: TP2's, 32 heads, 4 ``wo_a`` groups and ``wo_b`` K 4096,
``test_deepseek_v41_k2_gfx950.py`` ``tp_shapes``): ``selected_attention_rope`` -> the grouped
``wo_a`` decode GEMM with its quantizing epilogue -> the ``wo_b`` decode
GEMM into the Iris producer buffer -> ``iris_all_reduce_symmetric`` ->
``mhc_post`` -> ``mhc_apply_pre`` (``ffn_norm``) -> ``quantize_fp8``
(the shared expert's ``v41_quantize_fp8``) -> ``mhc_mixes`` (``hc_ffn_*``).
(Serving runs ``mhc_mixes`` on an aux stream, so the chain is the serialized
cost, not the step's critical path.)

Inputs, weights and references are the GPU tests' own
(``test/amd/gfx950/ops/monokernel/test_deepseek_v41_{k2,shared}_gfx950.py``),
so the bench measures exactly what the tests prove equal. As in
``k1_bench.py``, ``--layers`` layers' inputs and weights rotate, both sides
replay as CUDA graphs, the K2 graph bumps the mailbox step before each launch
and a graph of the bumps alone is timed and subtracted, and layer 0's outputs
of both sides are compared bit for bit before timing.

Run from the repository root under the host's GPU lease, for example:

    HIP_VISIBLE_DEVICES=0 python \\
        tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/k2_bench.py \\
        --part shared --rows 6 48 --layers 16 --replays 50
    HIP_VISIBLE_DEVICES=0,1,2,3 python \\
        tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/k2_bench.py \\
        --part attn --rows 6 48 --layers 4 --replays 50
    HIP_VISIBLE_DEVICES=6,7 python \\
        tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/k2_bench.py \\
        --part attn --world 2 --rows 6 12 24 48 --layers 4 --replays 50

The output is one JSON line per row count: median us per layer of each side
over ``--replays`` graph replays (each replay ``--layers`` launches), with the
min and max beside it; ``--part attn`` reports rank 0's numbers and every
rank's medians. ``--trace`` adds one traced launch's per-stage spans (rank
0's for ``--part attn``; ``trace.py`` stamps, ``k1_bench._stage_spans``; the
traced build is a separate compile). ``--part attn`` also times the regular
chain's attention kernel alone (``regular_attention``), the part the K2
``attn_split`` / ``attn_combine`` stages replace. ``--only-k2`` /
``--only-regular`` time one side alone (a kernel trace then holds only it).

``--att-dispatch {k2,regular}`` (``--part attn``) is the ATT hook: after the
layer-0 check and the per-layer warm launches it skips graph capture and
timing and runs ``--att-launches`` eager launches of K2 (or of the regular
chain), each after ``torch.cuda.synchronize(); dist.barrier()`` so every rank
enters the traced dispatch together, and prints each launch's per-kernel
dispatch ordinal (1-based, counted per kernel name as rocprofv3's
``ATT_KERNEL_ITERATION_RANGE`` counts them) to pass as
``ATT_KERNEL_ITERATION_RANGE='[n-n]'``.

``--part moe`` (``--world`` GPUs, one process a GPU): the stand-alone MoE
launches, ``k2.router_kernel`` -> ``k2.shared_kernel`` -> ``k2.experts_kernel``
(``JOIN`` of the shared partial, in-kernel MoE all-reduce), against the
regular MoE block on one stream: the router GEMV + sqrt-softplus top-6, the
shared expert's ``mm`` -> ``silu_and_mul_quantize_fp8_group32`` -> ``mm``,
the precomputed-route MXFP4 MoE, ``torch.add(routed, shared)`` into the Iris
producer buffer and ``iris_all_reduce_symmetric``. The router and shared
expert are also timed alone on both sides (``k2_router_minus_step_us``,
``regular_router_us``, ...), and the experts launch alone
(``k2_experts_minus_step_us``); ``--trace`` adds rank 0's per-stage spans of
one traced experts launch (``experts_trace_us``). Probes of the experts
launch (enablement only): ``--experts-prefetch`` (stage 1's K-loop
prefetch depth), ``--experts-block-n`` (the down tile; the bits are
checked), ``--experts-grid 512`` (two CTAs a CU: the launch hangs until the
stuck-poll fail-stop when its build allows one CTA a CU only) and
``--experts-x-cache .cg`` (non-volatile loads of rows other CTAs wrote:
a speed probe, not coherent). ``--att-dispatch k2`` (``--part moe``) runs
the ATT hook on the experts launch alone (``experts_kernel`` dispatch
ordinals, as for ``--part attn``). ``--att-dispatch k2`` (``--part
moe-chained``) runs it on the chained K2 (``attn_wo_kernel`` with the MoE;
its ordinals count the chained build's dispatches only: rocprofv3 counts per
code object, and the step-4 K2 is another build of the same kernel name). ``--experts-unaligned-w2`` leaves the
down weight's expert stride's alignment unstated (``experts.load_strides``
states both by default), which turns its tiles' 16-byte loads back into
byte loads: a probe of what the hint is worth. Serving runs the shared expert on an aux stream,
so the regular chain is the serialized cost, the ceiling of chaining these
stages into the K2 launch. Inputs are the stage tests' own
(``test_deepseek_v41_{route,shared,experts}_gfx950.py``).

``--part moe-chained`` (``--world`` GPUs, 4 or 2, one process a GPU): the
served K2 with the MoE chained (build step 5, ``attn_wo_plan(world,
ffn_seam=True, moe=True)``: attention -> ``wo_a`` -> ``wo_b`` -> attention
all-reduce -> FFN seam -> router / route, shared expert, routed experts,
the shared join and the MoE all-reduce in one launch) against what it
replaces in serving, the step-4 K2 launch (``--part attn``'s) followed by
the regular MoE block on its FFN input (router GEMV + sqrt-softplus top-6,
the shared expert's ``quantize_fp8`` -> ``mm`` ->
``silu_and_mul_quantize_fp8_group32`` -> ``mm``, the precomputed-route
MXFP4 MoE, ``torch.add(routed, shared)`` into the Iris producer buffer and
``iris_all_reduce_symmetric``), on one stream (``--world 2``: TP2's shapes,
the routed experts' regular direct decode serving through 12 rows there).
Each side bumps its own
mailbox step once a layer, so ``chained_saving_us`` is the difference of
the two medians per layer. Layer 0 is checked bit for bit first: the
chained launch's FFN seam against the step-4 launch's, and its route,
shared partial, MoE partial and MoE output against the regular MoE block
(``test_deepseek_v41_k2_gfx950._check_moe``). The attention inputs rotate
over ``--layers``; the MoE weights are one set (each rank's 1.7 GB of
expert weights exceed the MALL anyway; the 13 MB of gate and shared-expert
weights may stay cached on both sides alike). ``--trace`` adds rank 0's
per-stage spans of one traced chained launch.

``--summarize FILE...`` (no GPU) reads files of these JSON lines, one file a
tree or variant, and prints per file and row count: the runs, rank 0's K2
per layer minus the step (``k2_minus_step_us``) of each run with their median
[min, max], the lowest and highest single K2 replay over the runs, the
regular chain's median [min, max] of the run medians, the widest spread of
the ranks' K2 medians in a run, and whether every run had layer 0 equal bit
for bit.

``--summarize-trace FILE... [--trace-stages NAME...]`` (no GPU) reads the
same files' ``--trace`` spans (``trace_us`` or ``experts_trace_us``: each
stage's first and last wave's START, READY, END stamp, us from the launch's
first stamp) and prints per file, row count and stage the median over the
runs of: the first wave's START, the first and last wave's READY and END,
START-to-READY (first READY minus first START, last READY minus last START),
READY-to-END (first END minus first READY, last END minus last READY) and
the stage's window (last END minus first READY); with ``--trace-stages``
only those stages (in the order they were traced); with ``--trace-origin
STAGE`` the stamps are measured from that stage's last END in the same run
instead (the spans and windows do not change). The stamps are measured from
the launch's first stamp, so a traced launch that carries rank skew in an
earlier stage (the chained K2's seam) shifts the stamps of later stages;
``--trace-origin`` takes them from a stage of the same launch instead. A
stage a run did not stamp is left out of that stage's medians (``runs``
counts the runs that stamped it). Without ``--summarize-trace`` nothing
above changes.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import statistics
import sys
from datetime import timedelta
from pathlib import Path

import torch

_TEST = Path(__file__).resolve().parents[5] / "test"
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(_TEST),
    str(_TEST / "amd" / "gfx950" / "ops" / "monokernel"),
]


def _rendezvous() -> str:
    """A ``file://`` init_method for one spawned process group. A TCP port
    picked free and released can be taken by another process on a shared host
    before rank 0 binds it (EADDRINUSE at the TCP store)."""
    return f"file://{tempfile.mkdtemp(prefix='rdzv-')}/store"


def summarize(paths: list) -> list:
    """``--summarize``: one row a (file, row count) of the runs in ``paths``
    (``k2_bench --part attn``, ``--part moe`` or ``--part moe-chained`` JSON
    lines), as dicts. For ``--part moe`` each launch alone is summarized too
    (``k2_<launch>``: the router, shared and experts launches;
    ``regular_<part>``: the regular router and shared expert), for
    ``--part moe-chained`` the per-layer saving (``chained_saving``), median,
    min and max over the runs."""
    out = []
    for path in paths:
        runs: dict = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                runs.setdefault(d["rows"], []).append(d)
        for rows in sorted(runs):
            rs = runs[rows]
            k2 = [r["k2_minus_step_us"] for r in rs]
            reg = [r["regular_us"] for r in rs]
            out.append(
                {
                    "file": str(path),
                    "rows": rows,
                    "runs": len(rs),
                    "k2_minus_step_us": [round(x, 2) for x in k2],
                    "k2_median": round(statistics.median(k2), 2),
                    "k2_min": round(min(k2), 2),
                    "k2_max": round(max(k2), 2),
                    "k2_replay_min": round(
                        min(r["us_per_layer"]["k2"]["min"] for r in rs), 2
                    ),
                    "k2_replay_max": round(
                        max(r["us_per_layer"]["k2"]["max"] for r in rs), 2
                    ),
                    "regular_median": round(statistics.median(reg), 2),
                    "regular_min": round(min(reg), 2),
                    "regular_max": round(max(reg), 2),
                    "rank_spread_us": round(
                        max(
                            max(r["ranks_k2_minus_step_us"])
                            - min(r["ranks_k2_minus_step_us"])
                            for r in rs
                        ),
                        2,
                    ),
                    "bits_equal_layer0": all(r["bits_equal_layer0"] for r in rs),
                }
            )
            if rs[0].get("part") == "moe":
                for key in (
                    "k2_router_minus_step_us",
                    "k2_shared_minus_step_us",
                    "k2_experts_minus_step_us",
                    "regular_router_us",
                    "regular_shared_us",
                ):
                    xs = [r[key] for r in rs]
                    name = key.replace("_minus_step_us", "").replace("_us", "")
                    out[-1][f"{name}_median"] = round(statistics.median(xs), 2)
                    out[-1][f"{name}_min"] = round(min(xs), 2)
                    out[-1][f"{name}_max"] = round(max(xs), 2)
            if rs[0].get("part") == "moe-chained":
                xs = [r["chained_saving_us"] for r in rs]
                out[-1]["chained_saving_median"] = round(statistics.median(xs), 2)
                out[-1]["chained_saving_min"] = round(min(xs), 2)
                out[-1]["chained_saving_max"] = round(max(xs), 2)
    return out


def summarize_trace(
    paths: list, stages: list | None = None, origin: str | None = None
) -> list:
    """``--summarize-trace``: one row a (file, row count, stage) of the runs'
    traced spans in ``paths`` (``trace_us`` or ``experts_trace_us``, as
    ``k1_bench._stage_spans`` writes them), medians over the runs, as dicts.
    With ``origin`` the stamps are taken from that stage's last END in the
    same run."""
    out = []
    for path in paths:
        runs: dict = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                tr = d.get("trace_us") or d.get("experts_trace_us")
                if tr:
                    if origin and "end" not in tr.get(origin, {}):
                        raise SystemExit(
                            f"{path}: rows {d['rows']}: --trace-origin {origin} "
                            f"has no END stamp (stages: {', '.join(tr)})"
                        )
                    o = tr[origin]["end"][1] if origin else 0.0
                    tr = {
                        n: {k: [v - o for v in vs] for k, vs in c.items()}
                        for n, c in tr.items()
                    }
                    runs.setdefault(d["rows"], []).append(tr)
        for rows in sorted(runs):
            rs = runs[rows]
            traced = list(dict.fromkeys(n for r in rs for n in r))
            names = [n for n in traced if stages is None or n in stages]
            for name in names:
                cells = [r[name] for r in rs if r.get(name)]
                if not cells or not all(
                    k in c for c in cells for k in ("start", "ready", "end")
                ):
                    continue

                def med(f, cells=cells):
                    return round(statistics.median(f(c) for c in cells), 2)

                out.append(
                    {
                        "file": str(path),
                        "rows": rows,
                        "stage": name,
                        "origin": origin or "launch",
                        "runs": len(cells),
                        "start_first": med(lambda c: c["start"][0]),
                        "ready_first": med(lambda c: c["ready"][0]),
                        "ready_last": med(lambda c: c["ready"][1]),
                        "end_first": med(lambda c: c["end"][0]),
                        "end_last": med(lambda c: c["end"][1]),
                        "start_to_ready_first": med(
                            lambda c: c["ready"][0] - c["start"][0]
                        ),
                        "start_to_ready_last": med(
                            lambda c: c["ready"][1] - c["start"][1]
                        ),
                        "ready_to_end_first": med(
                            lambda c: c["end"][0] - c["ready"][0]
                        ),
                        "ready_to_end_last": med(lambda c: c["end"][1] - c["ready"][1]),
                        "window": med(lambda c: c["end"][1] - c["ready"][0]),
                    }
                )
    return out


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


def _warm(layers: int, step, launch, regular) -> None:
    """One K2 launch (a step bump each) and one regular chain per layer, the
    warm-up before capture (and before the ATT hook's eager launches)."""
    for i in range(layers):
        step.add_(1)
        launch(i)
        regular(i)


def _capture(
    layers: int, step, launch, regular, sync=None, extra=None, only=None
) -> dict:
    """Graphs of ``layers`` K2 launches (a step bump each), of the bumps
    alone and of the regular chain (and of each ``extra`` body); ``sync``
    runs before each capture (the TP group's barrier). ``only="k2"`` keeps
    the K2 and step graphs, ``only="regular"`` the regular ones."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    bodies = {
        "k2": lambda i: (step.add_(1), launch(i)),
        "step": lambda i: step.add_(1),
        "regular": regular,
        **(extra or {}),
    }
    if only == "k2":
        bodies = {n: b for n, b in bodies.items() if n in ("k2", "step")}
    elif only == "regular":
        bodies = {n: b for n, b in bodies.items() if n.startswith("regular")}
    with torch.cuda.stream(stream):
        _warm(layers, step, launch, regular)  # on the side stream before capture
        torch.cuda.synchronize()
        for name, body in bodies.items():
            if sync is not None:
                sync()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for i in range(layers):
                    body(i)
            graphs[name] = g
    torch.cuda.synchronize()
    return graphs


def _spans(launch, plan, num_warps: int) -> dict:
    """One traced launch's per-stage spans (us from its first stamp)."""
    from k1_bench import _stage_spans

    buf = torch.zeros(plan.grid, 128, num_warps, dtype=torch.int64, device="cuda")
    launch(buf)
    torch.cuda.synchronize()
    return _stage_spans(buf.cpu(), [s.name for s in plan.stages])


def _summary(us: dict, layers: int) -> dict:
    per = {name: {k: v / layers for k, v in d.items()} for name, d in us.items()}
    k2_us = per["k2"]["median"] - per["step"]["median"] if "k2" in per else None
    regular_us = per["regular"]["median"] if "regular" in per else None
    return {
        "us_per_layer": per,
        "k2_minus_step_us": k2_us,
        **{f"{n}_us": per[n]["median"] for n in per if n.startswith("regular_")},
        "regular_us": regular_us,
        "saving_us": (
            regular_us - k2_us if k2_us is not None and regular_us is not None else None
        ),
    }


# --- shared expert (one GPU) -------------------------------------------------


def bench_shared(rows: int, layers: int, replays: int, trace: bool = False) -> dict:
    import test_deepseek_v41_shared_gfx950 as ts
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2, shared
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
        HIDDEN,
        SWIGLU_LIMIT,
    )

    inter = ts.INTER
    plan = k2.shared_plan(rows, inter)
    constants = k2.shared_constants(rows, inter)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    step = torch.full((1,), 1, dtype=torch.int32, device="cuda")
    dev = dict(device="cuda")
    ins = [ts._inputs(rows, 300 + rows + i, "typical") for i in range(layers)]
    outs, ops = [], []
    for codes, scales, w_gu, w_gu_scales, w_down, w_down_scales in ins:
        act_codes = torch.empty((rows, inter), dtype=torch.uint8, **dev)
        act_scales = torch.empty((rows, inter // 32), dtype=torch.uint8, **dev)
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, **dev)
        outs.append((act_codes, act_scales, out))
        ops.append(
            (
                *(codes, scales, w_gu, w_gu_scales),
                torch.empty(constants["SPLITS"], rows, 2 * inter, **dev),
                act_codes.view(torch.float8_e4m3fn),
                act_scales,
                *(w_down, w_down_scales, out),
            )
        )

    def launch(i: int, trace_buf=None) -> None:
        k2.shared_kernel[(plan.grid,)](
            scratch,
            step,
            ops[i],
            trace_buf,
            PLAN=plan.key,
            **constants,
            num_warps=shared.NUM_WARPS,
            **extern_compile_options(),
        )

    def regular(i: int):
        codes, scales, w_gu, w_gu_scales, w_down, w_down_scales = ins[i]
        gate_up = ts._mm(codes, scales, w_gu, w_gu_scales)
        a_codes, a_scales = ts.silu_and_mul_quantize_fp8_group32(gate_up, SWIGLU_LIMIT)
        return a_codes, a_scales, ts._mm(a_codes, a_scales, w_down, w_down_scales)

    step.add_(1)
    launch(0)
    ref_codes, ref_scales, ref_out = regular(0)
    torch.cuda.synchronize()
    equal = (
        torch.equal(outs[0][0], ref_codes.view(torch.uint8))
        and torch.equal(outs[0][1], ref_scales.view(torch.uint8))
        and torch.equal(outs[0][2], ref_out)
    )
    graphs = _capture(layers, step, launch, regular)
    us = {name: _median_us(g, replays) for name, g in graphs.items()}
    spans = None
    if trace:
        for _ in range(2):  # the first traced launch compiles the traced build
            step.add_(1)
            spans = _spans(lambda buf: launch(0, buf), plan, shared.NUM_WARPS)
    return {
        "part": "shared",
        "rows": rows,
        "inter": inter,
        "layers": layers,
        "replays": replays,
        "bits_equal_layer0": equal,
        **_summary(us, layers),
        "trace_us": spans,
    }


# --- attention -> wo_a -> wo_b -> all-reduce -> FFN seam (TP group) ----------


def _k2_launcher(
    plan,
    scratch,
    step,
    inputs,
    weights,
    rank,
    world,
    bases,
    seam_in,
    fused_attn=False,
    moe_weights=None,
):
    """The test's ``_launch`` with every buffer allocated once (graph
    capture): returns the launch and its outputs (``moe_weights``: the
    chained MoE's too, ``attn_wo_plan(moe=True)``)."""
    import test_deepseek_v41_k2_gfx950 as tk
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        attn,
        k2,
        seam,
        wo,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
        HIDDEN,
        inter,
    )

    q, sink, segments, positions, cos_sin = inputs
    w_a, w_b, w_b_scales = weights
    groups, k, real_heads = tk.tp_shapes(world)
    moe = {} if moe_weights is None else dict(moe=True, inter=inter(world))
    rows = q.shape[0]
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    constants = k2.attn_wo_constants(
        rows,
        tk.HEADS,
        tk.SWA_WIDTH,
        tk.GLOBAL_WIDTH,
        groups,
        k,
        rank,
        world,
        True,
        tk.EPS,
        tk.HC_EPS,
        live_heads=real_heads,
        fused_attn=fused_attn,
        **moe,
    )
    splits, head_blocks = constants["SPLITS"], constants["HEAD_BLOCKS"]
    dev = dict(device="cuda")
    out = torch.empty_like(q)
    part = (
        torch.empty(rows, splits, tk.HEADS, 2, **dev),
        torch.empty(rows, splits, tk.HEADS, 512, **dev),
        torch.empty(rows, splits, 512, **dev),
        torch.empty(rows, splits, dtype=torch.int32, **dev),
        torch.empty(rows, head_blocks, dtype=torch.int32, **dev),
    )
    operands = (
        *(q, swa, swa_slots, swa_lens, glob, global_slots, global_lens, sink, out),
        *part,
        positions,
        cos_sin,
    )
    cols = groups * wo.WOA_N
    codes = torch.empty((rows, cols), dtype=torch.uint8, **dev)
    scales = torch.empty((rows, cols // 32), dtype=torch.uint8, **dev)
    woa_operands = (
        out,
        w_a,
        torch.empty(constants["WOA_SPLITS"], rows, cols, **dev),
        codes.view(torch.float8_e4m3fn),
        scales,
    )
    out_b = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, **dev)
    wo_operands = (
        codes.view(torch.float8_e4m3fn),
        scales,
        w_b,
        w_b_scales,
        torch.empty(constants["WO_SPLITS"], rows, HIDDEN, **dev),
        out_b,
    )
    reduced = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, **dev)
    seam_operands = tk._seam_buffers(rows, seam_in, reduced)
    table = seam.operand_table(seam_operands)
    moe_operands = moe_table = None
    if moe_weights is not None:
        moe_operands = tk._moe_buffers(rows, seam_operands, moe_weights, world)
        moe_table = k2.moe_operand_table(moe_operands)
    scalars = (
        q.stride(0),
        q.stride(1),
        swa.stride(0),
        swa_slots.stride(0),
        swa_slots.shape[1],
        glob.stride(0),
        global_slots.stride(0),
        tk.GLOBAL_WIDTH,
        out.stride(0),
        out.stride(1),
        tk.SCALE,
        swa.shape[0] * 64,
        glob.shape[0] * 64,
        tk.HEADS,
        cos_sin.stride(0),
    )

    def launch(trace_buf=None) -> None:
        k2.attn_wo_kernel[(plan.grid,)](
            scratch,
            step,
            operands,
            woa_operands,
            wo_operands,
            bases,
            reduced,
            table,
            trace_buf,
            *scalars,
            PLAN=plan.key,
            **constants,
            moe_table=moe_table,
            num_warps=attn.NUM_WARPS,
            **extern_compile_options(),
        )

    if moe_weights is not None:
        return launch, (out_b, reduced, seam_operands, moe_operands)
    return launch, (out_b, reduced, seam_operands)


def _attn_worker(
    rank,
    rendezvous,
    world,
    rows,
    context,
    layers,
    replays,
    trace,
    results,
    only=None,
    att_dispatch=None,
    att_launches=3,
    fused_attn=False,
):
    import test_deepseek_v41_k2_gfx950 as tk
    import torch.distributed as dist
    from tokenspeed_kernel.ops.communication._iris import get_or_create_context
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        iris_acquire_outputs,
        iris_all_reduce_symmetric,
    )
    from tokenspeed_kernel.ops.quantization import quantize_fp8
    from tokenspeed_kernel.ops.residual import mhc_apply_pre, mhc_mixes, mhc_post
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        gluon_mm_mxfp8_decode_num_counters_gfx950,
        launch_gluon_mm_mxfp8_decode_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2, wo
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import HIDDEN

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        heap = 1 << 30
        state = create_iris_state(
            dist.group.WORLD, rank, 0, rows * HIDDEN, torch.bfloat16, heap, dev
        )
        ctx = get_or_create_context(heap_size=heap)
        # The TP's per-rank shapes (TP4: 16 heads, 2 wo_a groups, wo_b K
        # 2048; TP2: 32, 4, 4096).
        groups, k, real_heads = tk.tp_shapes(world)
        plan = k2.attn_wo_plan(
            rows,
            tk.HEADS,
            tk.SWA_WIDTH,
            tk.GLOBAL_WIDTH,
            groups,
            k,
            world=world,
            ffn_seam=True,
            live_heads=real_heads,
            fused_attn=fused_attn,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        step = torch.full((1,), 1, dtype=torch.int32, device=dev)
        counters = torch.zeros(
            max(1, gluon_mm_mxfp8_decode_num_counters_gfx950(rows, HIDDEN, k)),
            dtype=torch.int32,
            device=dev,
        )
        (target,) = iris_acquire_outputs(state, ((rows, HIDDEN),))
        layer = []
        for i in range(layers):
            # Each rank its own heads' query, caches and weights; the seam's
            # residual streams and mixes are replicated (one seed a layer).
            seed = 31 * rows + 1000 * rank + 7 * i
            inputs = tk._inputs(rows, context, real_heads, True, seed)
            weights = tk._weights(seed + 1, world)
            seam_in = tuple(t.cuda() for t in tk._seam_inputs(rows, 77 * rows + i))
            launch, outs = _k2_launcher(
                plan,
                scratch,
                step,
                inputs,
                weights,
                rank,
                world,
                state.peers.bases,
                seam_in,
                fused_attn,
            )
            layer.append((inputs, weights, seam_in, launch, outs))

        def regular(i: int):
            inputs, (w_a, w_b, w_b_scales), seam_in, _, _ = layer[i]
            _, residual, post, comb, pre, weight, hc_fn, hc_scale, hc_base = seam_in
            attn_out = tk._reference(*inputs)
            x = attn_out.view(rows, tk.HEADS // 8, wo.WOA_K)[:, :groups]
            codes, scales = tk._woa_regular(x, w_a)
            launch_gluon_mm_mxfp8_decode_gfx950(
                codes,
                w_b,
                scales,
                w_b_scales,
                torch.bfloat16,
                alpha=None,
                block_size=[1, 32],
                counters=counters,
                out=target,
            )
            (reduced,) = iris_all_reduce_symmetric(state, (target,))
            settled = mhc_post(reduced, residual, post.unsqueeze(-1), comb)
            normed = mhc_apply_pre(settled, pre, norm_weight=weight, norm_eps=tk.EPS)
            q_codes, q_scales = quantize_fp8(
                normed,
                granularity="token_group",
                group_size=32,
                scale_encoding="ue8m0",
                enable_pdl=False,
                override=None,
                solution=None,
            )
            mixes = mhc_mixes(
                settled, hc_fn, hc_scale, hc_base, tk.EPS, tk.HC_EPS, tk.SINKHORN_ITERS
            )
            return reduced, settled, normed, q_codes, q_scales, mixes

        torch.cuda.synchronize()
        dist.barrier()
        # Layer 0, bit for bit: the launch's reduced output and FFN seam
        # against the regular chain's.
        step.add_(1)
        layer[0][3]()
        torch.cuda.synchronize()
        dist.barrier()
        ref = regular(0)
        torch.cuda.synchronize()
        out_b, reduced, seam_ops = layer[0][4]
        equal = torch.equal(reduced, ref[0])
        try:
            tk._check_ffn_seam(rows, ref[0], layer[0][2], seam_ops, rank)
        except AssertionError:
            equal = False
        dist.barrier()
        if att_dispatch is not None:
            results[rank] = _att_launches(
                rank,
                layers,
                step,
                lambda i: layer[i][3](),
                regular,
                att_dispatch,
                att_launches,
            )
            torch.cuda.synchronize()
            dist.barrier()
            return
        graphs = _capture(
            layers,
            step,
            lambda i: layer[i][3](),
            regular,
            sync=dist.barrier,
            extra={"regular_attention": lambda i: tk._reference(*layer[i][0])},
            only=only,
        )
        us = {}
        for name, g in graphs.items():
            torch.cuda.synchronize()
            dist.barrier()
            us[name] = _median_us(g, replays)
        spans = None
        if trace:
            from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import attn

            # The first traced launch compiles the traced build, at a
            # different time on each rank; the second is the one reported.
            for _ in range(2):
                torch.cuda.synchronize()
                dist.barrier()
                step.add_(1)
                spans = _spans(layer[0][3], plan, attn.NUM_WARPS)
        results[rank] = {
            "bits_equal_layer0": equal,
            **_summary(us, layers),
            "trace_us": spans,
        }
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _att_launches(
    rank, layers, step, launch, regular, side, launches, before=None
) -> dict:
    """The ATT hook: warm as before capture, then ``launches`` eager
    launches of ``side`` (``launch(0)`` or ``regular(0)``), each after a
    device sync and a TP barrier.

    A dispatch ordinal counts every dispatch of that kernel's code object in
    the process so far (rocprofv3 counts ``ATT_KERNEL_ITERATION_RANGE`` per
    code object, so another build of the same kernel name, such as
    ``--part moe-chained``'s step-4 K2, is not counted): the layer-0 check
    (one K2, one regular chain) and ``layers`` warm launches of each. Each
    kernel of the regular chain dispatches once a chain, so one ordinal names
    launch n of every chain kernel (a kernel the chain dispatches k times has
    its n-th chain at ``k`` times that). ``before``: the traced code object's
    dispatches before the eager launches when they are not ``1 + layers``."""
    import torch.distributed as dist

    _warm(layers, step, launch, regular)
    torch.cuda.synchronize()
    out = []
    for n in range(launches):
        torch.cuda.synchronize()
        dist.barrier()
        if side == "k2":
            step.add_(1)
            launch(0)
        else:
            regular(0)
        torch.cuda.synchronize()
        ordinal = (1 + layers if before is None else before) + n + 1
        if rank == 0:
            print(
                json.dumps(
                    {
                        "att_launch": n,
                        "side": side,
                        "kernel": (
                            "attn_wo_kernel" if side == "k2" else "each chain kernel"
                        ),
                        "dispatch_ordinal": ordinal,
                        "ATT_KERNEL_ITERATION_RANGE": f"[{ordinal}-{ordinal}]",
                    }
                ),
                flush=True,
            )
        out.append(ordinal)
    return {"att_dispatch": side, "att_ordinals": out}


def bench_attn(
    rows,
    world,
    context,
    layers,
    replays,
    trace=False,
    only=None,
    att_dispatch=None,
    att_launches=3,
    fused_attn=False,
) -> dict:
    import torch.multiprocessing as mp

    rendezvous = _rendezvous()
    manager = mp.Manager()
    results = manager.dict()
    mp.spawn(
        _attn_worker,
        args=(
            rendezvous,
            world,
            rows,
            context,
            layers,
            replays,
            trace,
            results,
            only,
            att_dispatch,
            att_launches,
            fused_attn,
        ),
        nprocs=world,
        join=True,
    )
    ranks = [results[r] for r in range(world)]
    if att_dispatch is not None:
        return {
            "part": "attn",
            "rows": rows,
            "world": world,
            "att_dispatch": att_dispatch,
            "att_ordinals_rank0": ranks[0]["att_ordinals"],
        }
    return {
        "part": "attn",
        "rows": rows,
        "world": world,
        "context": context,
        "layers": layers,
        "replays": replays,
        "fused_attn": fused_attn,
        "bits_equal_layer0": all(r["bits_equal_layer0"] for r in ranks),
        **{k: ranks[0][k] for k in ("us_per_layer", "k2_minus_step_us")},
        "regular_us": ranks[0]["regular_us"],
        "regular_attention_us": ranks[0].get("regular_attention_us"),
        "saving_us": ranks[0]["saving_us"],
        "ranks_k2_minus_step_us": [r["k2_minus_step_us"] for r in ranks],
        "ranks_regular_us": [r["regular_us"] for r in ranks],
        "trace_us": ranks[0]["trace_us"],
    }


# --- the served K2 with the MoE chained against step-4 K2 + regular MoE ------


def _moe_chained_worker(
    rank,
    rendezvous,
    world,
    rows,
    context,
    layers,
    replays,
    trace,
    results,
    att_dispatch=None,
    att_launches=3,
):
    import test_deepseek_v41_k2_gfx950 as tk
    import torch.distributed as dist
    from tokenspeed_kernel.ops.communication._iris import get_or_create_context
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        iris_acquire_outputs,
        iris_all_reduce_symmetric,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import attn, k2
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
        HIDDEN,
        inter,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        heap = 1 << 30
        state = create_iris_state(
            dist.group.WORLD, rank, 0, rows * HIDDEN, torch.bfloat16, heap, dev
        )
        ctx = get_or_create_context(heap_size=heap)
        groups, k, real_heads = tk.tp_shapes(world)
        args = (rows, tk.HEADS, tk.SWA_WIDTH, tk.GLOBAL_WIDTH, groups, k)
        common = dict(world=world, ffn_seam=True, live_heads=real_heads)
        plan4 = k2.attn_wo_plan(*args, **common)
        plan = k2.attn_wo_plan(*args, **common, moe=True, inter=inter(world))
        scratch4 = ctx.zeros((plan4.scratch_pairs,), dtype=torch.int64)
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        step4 = torch.full((1,), 1, dtype=torch.int32, device=dev)
        step = torch.full((1,), 1, dtype=torch.int32, device=dev)
        (target,) = iris_acquire_outputs(state, ((rows, HIDDEN),))
        mw = tk._moe_weights(rank, world)
        layer = []
        for i in range(layers):
            seed = 31 * rows + 1000 * rank + 7 * i
            inputs = tk._inputs(rows, context, real_heads, True, seed)
            weights = tk._weights(seed + 1, world)
            seam_in = tuple(t.cuda() for t in tk._seam_inputs(rows, 77 * rows + i))
            bases = state.peers.bases
            launch4, outs4 = _k2_launcher(
                plan4, scratch4, step4, inputs, weights, rank, world, bases, seam_in
            )
            launch, outs = _k2_launcher(
                plan,
                scratch,
                step,
                inputs,
                weights,
                rank,
                world,
                bases,
                seam_in,
                moe_weights=mw,
            )
            layer.append((launch, outs, launch4, outs4))

        def regular(i: int):
            # The switch-off served layer: the step-4 K2, then the regular
            # MoE block on its FFN input, its partial into the Iris
            # producer buffer and the MoE all-reduce.
            _, _, launch4, outs4 = layer[i]
            step4.add_(1)
            launch4()
            tk._moe_regular(outs4[2][8], mw, world, out=target)
            return iris_all_reduce_symmetric(state, (target,))[0]

        torch.cuda.synchronize()
        dist.barrier()
        # Layer 0, bit for bit.
        step.add_(1)
        layer[0][0]()
        step4.add_(1)
        layer[0][2]()
        torch.cuda.synchronize()
        dist.barrier()
        seam_ops, moe_ops = layer[0][1][2], layer[0][1][3]
        equal = all(
            torch.equal(a, b) for a, b in zip(seam_ops[6:11], layer[0][3][2][6:11])
        )
        try:
            tk._check_moe(state, seam_ops, moe_ops, mw, world, rank)
        except AssertionError:
            equal = False
        torch.cuda.synchronize()
        dist.barrier()
        if att_dispatch is not None:
            # rocprofv3 counts ATT_KERNEL_ITERATION_RANGE per code object:
            # the step-4 K2 is another build of attn_wo_kernel, so only the
            # chained build's check and warm launches come before.
            results[rank] = _att_launches(
                rank,
                layers,
                step,
                lambda i: layer[i][0](),
                regular,
                att_dispatch,
                att_launches,
            )
            torch.cuda.synchronize()
            dist.barrier()
            return
        graphs = _capture(
            layers, step, lambda i: layer[i][0](), regular, sync=dist.barrier
        )
        us = {}
        for name, g in graphs.items():
            torch.cuda.synchronize()
            dist.barrier()
            us[name] = _median_us(g, replays)
        spans = None
        if trace:
            for _ in range(2):  # the first traced launch compiles its build
                torch.cuda.synchronize()
                dist.barrier()
                step.add_(1)
                spans = _spans(layer[0][0], plan, attn.NUM_WARPS)
        summary = _summary(us, layers)
        per = summary["us_per_layer"]
        results[rank] = {
            "bits_equal_layer0": equal,
            **summary,
            "chained_us": per["k2"]["median"],
            "chained_saving_us": per["regular"]["median"] - per["k2"]["median"],
            "trace_us": spans,
        }
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def bench_moe_chained(
    rows,
    world,
    context,
    layers,
    replays,
    trace=False,
    att_dispatch=None,
    att_launches=3,
) -> dict:
    import torch.multiprocessing as mp

    rendezvous = _rendezvous()
    manager = mp.Manager()
    results = manager.dict()
    mp.spawn(
        _moe_chained_worker,
        args=(
            rendezvous,
            world,
            rows,
            context,
            layers,
            replays,
            trace,
            results,
            att_dispatch,
            att_launches,
        ),
        nprocs=world,
        join=True,
    )
    ranks = [results[r] for r in range(world)]
    if att_dispatch is not None:
        return {
            "part": "moe-chained",
            "rows": rows,
            "world": world,
            "att_dispatch": att_dispatch,
            "att_ordinals_rank0": ranks[0]["att_ordinals"],
        }
    return {
        "part": "moe-chained",
        "rows": rows,
        "world": world,
        "context": context,
        "layers": layers,
        "replays": replays,
        "bits_equal_layer0": all(r["bits_equal_layer0"] for r in ranks),
        "us_per_layer": ranks[0]["us_per_layer"],
        "k2_minus_step_us": ranks[0]["k2_minus_step_us"],
        "ranks_k2_minus_step_us": [r["k2_minus_step_us"] for r in ranks],
        "chained_us": ranks[0]["chained_us"],
        "regular_us": ranks[0]["regular_us"],
        "chained_saving_us": ranks[0]["chained_saving_us"],
        "ranks_chained_us": [r["chained_us"] for r in ranks],
        "ranks_regular_us": [r["regular_us"] for r in ranks],
        "trace_us": ranks[0]["trace_us"],
    }


# --- MoE: router + shared expert + routed experts + MoE all-reduce (TP group)


def _moe_worker(
    rank,
    rendezvous,
    world,
    rows,
    layers,
    replays,
    results,
    only=None,
    trace=False,
    experts_grid=256,
    experts_prefetch=None,
    experts_block_n=None,
    experts_x_cache=None,
    experts_ug_block_n=None,
    att_dispatch=None,
    att_launches=3,
    experts_unaligned_w2=False,
):
    """``--part moe`` on one rank: the stand-alone MoE launches
    (``k2.router_kernel`` -> ``k2.shared_kernel`` -> ``k2.experts_kernel``
    with ``JOIN`` and the in-kernel MoE all-reduce) against the regular MoE
    block on one stream (the router GEMV + sqrt-softplus top-6, the shared
    expert's ``mm`` -> ``silu_and_mul_quantize_fp8_group32`` -> ``mm``, the
    precomputed-route MXFP4 MoE, ``torch.add(routed, shared)`` into the Iris
    producer buffer and ``iris_all_reduce_symmetric``). Inputs and
    references are the stage tests' own (``test_deepseek_v41_{route,shared,
    experts}_gfx950.py``); rows and routes replicated over the ranks, each
    rank its own expert shard and shared-expert weights."""
    import test_deepseek_v41_experts_gfx950 as te
    import test_deepseek_v41_route_gfx950 as tr
    import test_deepseek_v41_shared_gfx950 as ts
    import torch.distributed as dist
    from tokenspeed_kernel.ops.communication._iris import get_or_create_context
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        iris_acquire_outputs,
        iris_all_reduce_symmetric,
    )
    from tokenspeed_kernel.ops.quantization import quantize_fp8
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        experts,
        k2,
        route,
        shared,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
        HIDDEN,
        ROUTED,
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        TOPK,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.moe import (
        gluon_mxfp_precomputed_mxfp4_fused_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
        empty_swizzled_cdna4_mxfp4_scale,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=900),
    )
    try:
        dev = torch.device(f"cuda:{rank}")
        heap = 256 << 20
        state = create_iris_state(
            dist.group.WORLD, rank, 0, rows * HIDDEN, torch.bfloat16, heap, dev
        )
        ctx = get_or_create_context(heap_size=heap)
        inter = te.INTER
        r_plan = k2.router_plan(rows)
        s_plan = k2.shared_plan(rows, inter)
        e_plan = k2.experts_plan(
            rows,
            inter,
            world,
            grid=experts_grid,
            block_n=experts_block_n,
            **({"ug_block_n": experts_ug_block_n} if experts_ug_block_n else {}),
        )
        s_const = k2.shared_constants(rows, inter)
        e_const = k2.experts_constants(rows, inter, rank=rank, world=world)
        if experts_prefetch is not None:
            # Stage 1's K-loop prefetch depth (load timing only; the
            # arithmetic and its order are unchanged, so the bits are too).
            e_const["PREFETCH"] = experts_prefetch
        if experts_block_n is not None:
            # The down tile's columns: each output element's K order and
            # MFMA are the same at any tile width, which the layer-0 check
            # confirms against the regular kernel.
            e_const["S2_BLOCK_N"] = experts_block_n
        if experts_x_cache is not None:
            # A speed probe only: not coherent with other CTAs' stores
            # (k2.experts_kernel), so the layer-0 check can pass by luck.
            e_const["X_CACHE"] = experts_x_cache
        if experts_ug_block_n is not None:
            e_const["UG_BLOCK_N"] = experts_ug_block_n
        if experts_unaligned_w2:
            e_const["ALIGN_W2_STRIDE"] = False
        r_scratch = torch.zeros(r_plan.scratch_pairs, dtype=torch.int64, device=dev)
        s_scratch = torch.zeros(s_plan.scratch_pairs, dtype=torch.int64, device=dev)
        e_scratch = ctx.zeros((e_plan.scratch_pairs,), dtype=torch.int64)
        step = torch.full((1,), 1, dtype=torch.int32, device=dev)
        (target,) = iris_acquire_outputs(state, ((rows, HIDDEN),))
        f32 = dict(device=dev)
        layer = []
        for i in range(layers):
            # The FFN input and the gate replicated (one seed a layer); the
            # shared expert's and the experts' weights per rank.
            x, w_r, bias, hash_table, token_ids = tr._inputs(rows, 900 + 13 * rows + i)
            codes, scales = quantize_fp8(
                x,
                granularity="token_group",
                group_size=32,
                scale_encoding="ue8m0",
                enable_pdl=False,
                override=None,
                solution=None,
            )
            _, _, w_gu, w_gu_s, w_dn, w_dn_s = ts._inputs(
                rows, 300 + 1000 * rank + i, "typical"
            )
            wt = te._weights(4100 + 17 * rank + 1009 * i)
            r_out = (
                torch.empty((route.SPLITS, rows, ROUTED), **f32),
                torch.empty((rows, TOPK), **f32),
                torch.empty((rows, TOPK), dtype=torch.int32, **f32),
            )
            r_ops = (x, w_r, r_out[0], bias, hash_table, token_ids, r_out[1], r_out[2])
            act_codes = torch.empty((rows, inter), dtype=torch.uint8, **f32)
            act_scales = torch.empty((rows, inter // 32), dtype=torch.uint8, **f32)
            sh_out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, **f32)
            s_ops = (
                *(codes, scales, w_gu, w_gu_s),
                torch.empty(s_const["SPLITS"], rows, 2 * inter, **f32),
                act_codes.view(torch.float8_e4m3fn),
                act_scales,
                *(w_dn, w_dn_s, sh_out),
            )
            q = torch.empty((rows, HIDDEN // 2), dtype=torch.uint8, **f32)
            q_scale = empty_swizzled_cdna4_mxfp4_scale(rows, HIDDEN // 32, device=dev)
            mid = torch.empty((rows * TOPK, inter // 2), dtype=torch.uint8, **f32)
            mid_scale = empty_swizzled_cdna4_mxfp4_scale(
                rows * TOPK, inter // 32, device=dev
            )
            joined = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, **f32)
            reduced = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, **f32)
            strides = torch.tensor(
                experts.stride_table(
                    q_scale, wt.w13, wt.w13_scale, mid_scale, wt.w2, wt.w2_scale
                ),
                dtype=torch.int32,
                **f32,
            )
            e_ops = (
                *(x, q, q_scale, wt.w13, wt.w13_scale, r_out[2], r_out[1]),
                *(mid, mid_scale, wt.w2, wt.w2_scale, sh_out, joined),
            )
            layer.append(
                dict(
                    x=x,
                    w_r=w_r,
                    bias=bias,
                    codes=codes,
                    scales=scales,
                    sh=(w_gu, w_gu_s, w_dn, w_dn_s),
                    wt=wt,
                    r_ops=r_ops,
                    s_ops=s_ops,
                    e_ops=e_ops,
                    strides=strides,
                    r_out=r_out,
                    sh_out=sh_out,
                    joined=joined,
                    reduced=reduced,
                )
            )

        def router(i):
            k2.router_kernel[(r_plan.grid,)](
                r_scratch,
                step,
                layer[i]["r_ops"],
                None,
                r_plan.key,
                True,
                False,
                True,
                ROUTED_SCALE,
                num_warps=route.NUM_WARPS,
                **extern_compile_options(),
            )

        def shared_expert(i):
            k2.shared_kernel[(s_plan.grid,)](
                s_scratch,
                step,
                layer[i]["s_ops"],
                None,
                PLAN=s_plan.key,
                **s_const,
                num_warps=shared.NUM_WARPS,
                **extern_compile_options(),
            )

        def routed(i, trace_buf=None):
            d = layer[i]
            k2.experts_kernel[(e_plan.grid,)](
                e_scratch,
                step,
                d["e_ops"],
                d["strides"],
                state.peers.bases,
                d["reduced"],
                trace_buf,
                PLAN=e_plan.key,
                **e_const,
                num_warps=experts.NUM_WARPS,
                **extern_compile_options(),
            )

        def launch(i):
            router(i)
            shared_expert(i)
            routed(i)

        def reg_router(i):
            d = layer[i]
            _, weights, ids = tr._regular(
                d["x"], d["w_r"], d["bias"], None, None, False
            )
            return weights, ids

        def reg_shared(i):
            d = layer[i]
            w_gu, w_gu_s, w_dn, w_dn_s = d["sh"]
            gate_up = ts._mm(d["codes"], d["scales"], w_gu, w_gu_s)
            a_codes, a_scales = ts.silu_and_mul_quantize_fp8_group32(
                gate_up, SWIGLU_LIMIT
            )
            return ts._mm(a_codes, a_scales, w_dn, w_dn_s)

        def reg_routed(i, weights, ids, sh):
            d = layer[i]
            wt = d["wt"]
            out = gluon_mxfp_precomputed_mxfp4_fused_moe(
                d["x"],
                weights,
                ids,
                wt.w13_weight,
                wt.w2_weight,
                w13_mx_scale=wt.w13_mx_scale,
                w2_mx_scale=wt.w2_mx_scale,
                expert_start=0,
                global_num_experts=ROUTED,
                do_finalize=True,
                x_quantized=None,
                **te.SWIGLU,
            )
            torch.add(out, sh, out=target)
            (red,) = iris_all_reduce_symmetric(state, (target,))
            return red

        def regular(i):
            weights, ids = reg_router(i)
            sh = reg_shared(i)
            return weights, ids, sh, reg_routed(i, weights, ids, sh)

        torch.cuda.synchronize()
        dist.barrier()
        step.add_(1)
        launch(0)
        torch.cuda.synchronize()
        dist.barrier()
        ref = regular(0)
        torch.cuda.synchronize()
        d = layer[0]
        checks = {
            "route_weights": torch.equal(d["r_out"][1], ref[0]),
            "route_ids": torch.equal(d["r_out"][2], ref[1]),
            "shared": torch.equal(d["sh_out"], ref[2]),
            "reduced": torch.equal(d["reduced"], ref[3]),
        }
        dist.barrier()
        if att_dispatch is not None:
            # The ATT hook (as --part attn's): the experts launch alone,
            # ``layers`` warm launches, then eager launches after a sync and
            # TP barrier each; ordinals count experts_kernel's dispatches in
            # this process (the layer-0 check is the first).
            for i in range(layers):
                step.add_(1)
                routed(i)
            torch.cuda.synchronize()
            ordinals = []
            for n in range(att_launches):
                torch.cuda.synchronize()
                dist.barrier()
                step.add_(1)
                routed(0)
                torch.cuda.synchronize()
                ordinal = 1 + layers + n + 1
                if rank == 0:
                    print(
                        json.dumps(
                            {
                                "att_launch": n,
                                "kernel": "experts_kernel",
                                "dispatch_ordinal": ordinal,
                                "ATT_KERNEL_ITERATION_RANGE": f"[{ordinal}-{ordinal}]",
                            }
                        ),
                        flush=True,
                    )
                ordinals.append(ordinal)
            results[rank] = {"att_ordinals": ordinals}
            torch.cuda.synchronize()
            dist.barrier()
            return
        extra = {
            "k2_router": lambda i: (step.add_(1), router(i)),
            "k2_shared": lambda i: (step.add_(1), shared_expert(i)),
            "k2_experts": lambda i: (step.add_(1), routed(i)),
            "regular_router": reg_router,
            "regular_shared": reg_shared,
        }
        graphs = _capture(
            layers, step, launch, regular, sync=dist.barrier, extra=extra, only=only
        )
        us = {}
        for name, g in graphs.items():
            torch.cuda.synchronize()
            dist.barrier()
            us[name] = _median_us(g, replays)
        summary = _summary(us, layers)
        per = summary["us_per_layer"]
        for name in ("k2_router", "k2_shared", "k2_experts"):
            if name in per and "step" in per:
                summary[f"{name}_minus_step_us"] = (
                    per[name]["median"] - per["step"]["median"]
                )
        spans = None
        if trace:
            # The first traced launch compiles the traced build, at a
            # different time on each rank; the second is the one reported.
            for _ in range(2):
                torch.cuda.synchronize()
                dist.barrier()
                step.add_(1)
                spans = _spans(lambda buf: routed(0, buf), e_plan, experts.NUM_WARPS)
        results[rank] = {
            "bits_equal_layer0": all(checks.values()),
            "checks_layer0": checks,
            **summary,
            "experts_trace_us": spans,
        }
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def bench_moe(
    rows,
    world,
    layers,
    replays,
    only=None,
    trace=False,
    experts_grid=256,
    experts_prefetch=None,
    experts_block_n=None,
    experts_x_cache=None,
    experts_ug_block_n=None,
    att_dispatch=None,
    att_launches=3,
    experts_unaligned_w2=False,
) -> dict:
    import torch.multiprocessing as mp

    rendezvous = _rendezvous()
    manager = mp.Manager()
    results = manager.dict()
    mp.spawn(
        _moe_worker,
        args=(
            rendezvous,
            world,
            rows,
            layers,
            replays,
            results,
            only,
            trace,
            experts_grid,
            experts_prefetch,
            experts_block_n,
            experts_x_cache,
            experts_ug_block_n,
            att_dispatch,
            att_launches,
            experts_unaligned_w2,
        ),
        nprocs=world,
        join=True,
    )
    ranks = [results[r] for r in range(world)]
    r0 = ranks[0]
    if att_dispatch is not None:
        return {
            "part": "moe",
            "rows": rows,
            "world": world,
            "att_dispatch": att_dispatch,
            "att_ordinals_rank0": r0["att_ordinals"],
        }
    return {
        "part": "moe",
        "rows": rows,
        "world": world,
        "layers": layers,
        "replays": replays,
        "experts_grid": experts_grid,
        "experts_prefetch": experts_prefetch,
        "experts_block_n": experts_block_n,
        "experts_x_cache": experts_x_cache,
        "experts_ug_block_n": experts_ug_block_n,
        "experts_unaligned_w2": experts_unaligned_w2,
        "bits_equal_layer0": all(r["bits_equal_layer0"] for r in ranks),
        "checks_layer0_rank0": r0["checks_layer0"],
        "us_per_layer": r0["us_per_layer"],
        "k2_minus_step_us": r0["k2_minus_step_us"],
        "k2_router_minus_step_us": r0.get("k2_router_minus_step_us"),
        "k2_shared_minus_step_us": r0.get("k2_shared_minus_step_us"),
        "k2_experts_minus_step_us": r0.get("k2_experts_minus_step_us"),
        "regular_us": r0["regular_us"],
        "regular_router_us": r0.get("regular_router_us"),
        "regular_shared_us": r0.get("regular_shared_us"),
        "saving_us": r0["saving_us"],
        "ranks_k2_minus_step_us": [r["k2_minus_step_us"] for r in ranks],
        "ranks_regular_us": [r["regular_us"] for r in ranks],
        "experts_trace_us": r0["experts_trace_us"],
    }


def main() -> None:
    if "--summarize-trace" in sys.argv[1:]:
        summary = argparse.ArgumentParser(description="summarize k2_bench trace spans")
        summary.add_argument(
            "--summarize-trace", nargs="+", required=True, metavar="FILE"
        )
        summary.add_argument("--trace-stages", nargs="+", default=None, metavar="NAME")
        summary.add_argument("--trace-origin", default=None, metavar="STAGE")
        a = summary.parse_args()
        for row in summarize_trace(a.summarize_trace, a.trace_stages, a.trace_origin):
            print(json.dumps(row), flush=True)
        return
    if "--summarize" in sys.argv[1:]:
        summary = argparse.ArgumentParser(description="summarize k2_bench JSON lines")
        summary.add_argument("--summarize", nargs="+", required=True, metavar="FILE")
        for row in summarize(summary.parse_args().summarize):
            print(json.dumps(row), flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--part", choices=("shared", "attn", "moe", "moe-chained"), required=True
    )
    parser.add_argument("--rows", type=int, nargs="+", default=[6, 48])
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument(
        "--world",
        type=int,
        default=4,
        help="attn / moe: TP ranks; attn takes the TP's per-rank shapes "
        "(2: TP2's 32 heads, 4 wo_a groups, wo_b K 4096)",
    )
    parser.add_argument(
        "--context", type=int, default=70000, help="attn: the test's context length"
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="also run one traced launch and report each stage's first and "
        "last wave start / ready / computed / end (us)",
    )
    side = parser.add_mutually_exclusive_group()
    side.add_argument("--only-k2", action="store_true", help="time K2 alone")
    side.add_argument(
        "--only-regular", action="store_true", help="time the regular chain alone"
    )
    side.add_argument(
        "--att-dispatch",
        choices=("k2", "regular"),
        default=None,
        help="attn (k2 or regular), moe / moe-chained (k2): no graphs or timing; "
        "eager launches of one side for ATT, each after a sync and TP barrier, "
        "printing per-kernel dispatch ordinals",
    )
    parser.add_argument(
        "--att-launches", type=int, default=3, help="eager launches for --att-dispatch"
    )
    parser.add_argument(
        "--fused-attn",
        action="store_true",
        help="attn: the decode-shaped attention variant (attn_wo_plan(fused_attn="
        "True): one live head group a split task, the row's last split merging; "
        "bits_equal_layer0 then reports bit identity, which the variant does not "
        "promise)",
    )
    parser.add_argument(
        "--experts-grid",
        type=int,
        choices=(256, 512),
        default=256,
        help="moe: resident CTAs of the experts launch (512: two a CU, a probe)",
    )
    parser.add_argument(
        "--experts-prefetch",
        type=int,
        default=None,
        help="moe: override stage 1's K-loop prefetch depth (the launch's, "
        "experts.stage_config, by default; 0 is the regular dispatch's; a probe)",
    )
    parser.add_argument(
        "--experts-block-n",
        type=int,
        choices=(16, 32, 64, 128),
        default=None,
        help="moe: override the down stage's column tile (the launch's, "
        "experts.stage_config, by default; 16 below 12 rows and 32 from 12 "
        "are the regular dispatch's; a probe, checked bit for bit)",
    )
    parser.add_argument(
        "--experts-x-cache",
        choices=(".cv", ".cg"),
        default=None,
        help="moe: the experts stages' modifier for rows other CTAs wrote "
        "(.cv by default; .cg is a speed probe only, not coherent)",
    )
    parser.add_argument(
        "--experts-ug-block-n",
        type=int,
        choices=(64, 128),
        default=None,
        help="moe: override stage 1's gate/up columns a task (the launch's "
        "by default; 64 is the regular kernel's; a probe, checked bit for bit)",
    )
    parser.add_argument(
        "--experts-unaligned-w2",
        action="store_true",
        help="moe: leave the down weight's expert stride's 16-byte alignment "
        "unstated (experts.load_strides ALIGN_W2, stated by default; a probe, "
        "checked bit for bit)",
    )
    args = parser.parse_args()
    only = "k2" if args.only_k2 else "regular" if args.only_regular else None
    if args.att_dispatch is not None and args.part == "shared":
        parser.error("--att-dispatch needs --part attn or moe")
    if args.part == "moe" and args.att_dispatch == "regular":
        parser.error("--part moe --att-dispatch takes k2 (the experts launch)")
    if args.part == "attn" and args.world not in (2, 4):
        parser.error("--part attn serves TP4 or TP2 (--world 4 or 2)")
    if args.part == "moe-chained" and args.world not in (2, 4):
        # The chained MoE serves TP4 and TP2.
        parser.error("--part moe-chained serves --world 4 or 2")
    if args.part == "moe-chained" and args.att_dispatch == "regular":
        parser.error("--part moe-chained --att-dispatch takes k2 (the chained K2)")
    if args.part == "moe" and args.world != 4:
        # The stage tests' MoE inputs it takes are TP4's (576 columns a
        # rank).
        parser.error("--part moe is TP4 only (--world 4)")
    for rows in args.rows:
        if args.part == "shared":
            result = bench_shared(rows, args.layers or 16, args.replays, args.trace)
        elif args.part == "moe-chained":
            result = bench_moe_chained(
                rows,
                args.world,
                args.context,
                args.layers or 4,
                args.replays,
                args.trace,
                args.att_dispatch,
                args.att_launches,
            )
        elif args.part == "moe":
            result = bench_moe(
                rows,
                args.world,
                args.layers or 4,
                args.replays,
                only,
                args.trace,
                args.experts_grid,
                args.experts_prefetch,
                args.experts_block_n,
                args.experts_x_cache,
                args.experts_ug_block_n,
                args.att_dispatch,
                args.att_launches,
                args.experts_unaligned_w2,
            )
        else:
            result = bench_attn(
                rows,
                args.world,
                args.context,
                args.layers or 4,
                args.replays,
                args.trace,
                only,
                args.att_dispatch,
                args.att_launches,
                args.fused_attn,
            )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
