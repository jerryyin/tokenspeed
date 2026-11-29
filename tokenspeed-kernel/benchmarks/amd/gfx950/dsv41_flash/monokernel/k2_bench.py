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
they replace, at TP4 (enablement numbers for iteration, not claims).

``--part shared`` (one GPU): the shared-expert launch (``k2.shared_kernel``)
against the regular decode shared expert, ``mm(quant="mxfp8")`` gate/up ->
``silu_and_mul_quantize_fp8_group32`` -> ``mm(quant="mxfp8")`` down.

``--part attn`` (``--world`` GPUs, one process a GPU, the TP group): the
chained launch ``k2.attn_wo_kernel`` with the in-kernel attention all-reduce
and the FFN mHC seam (``attn_wo_plan(world, ffn_seam=True)``) against the
regular chain on one stream: ``selected_attention_rope`` -> the grouped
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

``--summarize FILE...`` (no GPU) reads files of these JSON lines, one file a
tree or variant, and prints per file and row count: the runs, rank 0's K2
per layer minus the step (``k2_minus_step_us``) of each run with their median
[min, max], the lowest and highest single K2 replay over the runs, the
regular chain's median [min, max] of the run medians, the widest spread of
the ranks' K2 medians in a run, and whether every run had layer 0 equal bit
for bit.
"""

from __future__ import annotations

import argparse
import json
import socket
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


def _med(values: list) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def summarize(paths: list) -> list:
    """``--summarize``: one row a (file, row count) of the runs in ``paths``
    (``k2_bench --part attn`` JSON lines), as dicts."""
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
                    "k2_median": round(_med(k2), 2),
                    "k2_min": round(min(k2), 2),
                    "k2_max": round(max(k2), 2),
                    "k2_replay_min": round(
                        min(r["us_per_layer"]["k2"]["min"] for r in rs), 2
                    ),
                    "k2_replay_max": round(
                        max(r["us_per_layer"]["k2"]["max"] for r in rs), 2
                    ),
                    "regular_median": round(_med(reg), 2),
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


def _k2_launcher(plan, scratch, step, inputs, weights, rank, world, bases, seam_in):
    """The test's ``_launch`` with every buffer allocated once (graph
    capture): returns the launch and its outputs."""
    import test_deepseek_v41_k2_gfx950 as tk
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        attn,
        k2,
        seam,
        wo,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import HIDDEN

    q, sink, segments, positions, cos_sin = inputs
    w_a, w_b, w_b_scales = weights
    rows = q.shape[0]
    swa, swa_slots, swa_lens, glob, global_slots, global_lens = segments
    constants = k2.attn_wo_constants(
        rows,
        tk.HEADS,
        tk.SWA_WIDTH,
        tk.GLOBAL_WIDTH,
        tk.GROUPS,
        tk.K,
        rank,
        world,
        True,
        tk.EPS,
        tk.HC_EPS,
        live_heads=tk.REAL_HEADS,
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
    cols = tk.GROUPS * wo.WOA_N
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
            num_warps=attn.NUM_WARPS,
            **extern_compile_options(),
        )

    return launch, (out_b, reduced, seam_operands)


def _attn_worker(
    rank,
    port,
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
        init_method=f"tcp://localhost:{port}",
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
        plan = k2.attn_wo_plan(
            rows,
            tk.HEADS,
            tk.SWA_WIDTH,
            tk.GLOBAL_WIDTH,
            tk.GROUPS,
            tk.K,
            world=world,
            ffn_seam=True,
            live_heads=tk.REAL_HEADS,
        )
        scratch = ctx.zeros((plan.scratch_pairs,), dtype=torch.int64)
        step = torch.full((1,), 1, dtype=torch.int32, device=dev)
        counters = torch.zeros(
            max(1, gluon_mm_mxfp8_decode_num_counters_gfx950(rows, HIDDEN, tk.K)),
            dtype=torch.int32,
            device=dev,
        )
        (target,) = iris_acquire_outputs(state, ((rows, HIDDEN),))
        layer = []
        for i in range(layers):
            # Each rank its own heads' query, caches and weights; the seam's
            # residual streams and mixes are replicated (one seed a layer).
            seed = 31 * rows + 1000 * rank + 7 * i
            inputs = tk._inputs(rows, context, tk.REAL_HEADS, True, seed)
            weights = tk._weights(seed + 1)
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
            )
            layer.append((inputs, weights, seam_in, launch, outs))

        def regular(i: int):
            inputs, (w_a, w_b, w_b_scales), seam_in, _, _ = layer[i]
            _, residual, post, comb, pre, weight, hc_fn, hc_scale, hc_base = seam_in
            attn_out = tk._reference(*inputs)
            x = attn_out.view(rows, tk.HEADS // 8, wo.WOA_K)[:, : tk.GROUPS]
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
                rank, layers, step, layer, regular, att_dispatch, att_launches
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


def _att_launches(rank, layers, step, layer, regular, side, launches) -> dict:
    """The ATT hook: warm as before capture, then ``launches`` eager
    launches of ``side``, each after a device sync and a TP barrier.

    A dispatch ordinal counts every dispatch of that kernel in the process
    so far: the layer-0 check (one K2, one regular chain) and ``layers``
    warm launches of each. Each kernel of the regular chain dispatches once
    a chain, so one ordinal names launch n of every chain kernel (a kernel
    the chain dispatches k times has its n-th chain at ``k`` times that)."""
    import torch.distributed as dist

    _warm(layers, step, lambda i: layer[i][3](), regular)
    torch.cuda.synchronize()
    out = []
    for n in range(launches):
        torch.cuda.synchronize()
        dist.barrier()
        if side == "k2":
            step.add_(1)
            layer[0][3]()
        else:
            regular(0)
        torch.cuda.synchronize()
        ordinal = 1 + layers + n + 1
        if rank == 0:
            print(
                json.dumps(
                    {
                        "att_launch": n,
                        "side": side,
                        "kernel": "attn_wo_kernel"
                        if side == "k2"
                        else "each chain kernel",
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
) -> dict:
    import torch.multiprocessing as mp

    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    manager = mp.Manager()
    results = manager.dict()
    mp.spawn(
        _attn_worker,
        args=(
            port,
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
        "bits_equal_layer0": all(r["bits_equal_layer0"] for r in ranks),
        **{k: ranks[0][k] for k in ("us_per_layer", "k2_minus_step_us")},
        "regular_us": ranks[0]["regular_us"],
        "regular_attention_us": ranks[0].get("regular_attention_us"),
        "saving_us": ranks[0]["saving_us"],
        "ranks_k2_minus_step_us": [r["k2_minus_step_us"] for r in ranks],
        "ranks_regular_us": [r["regular_us"] for r in ranks],
        "trace_us": ranks[0]["trace_us"],
    }


def main() -> None:
    if "--summarize" in sys.argv[1:]:
        summary = argparse.ArgumentParser(description="summarize k2_bench JSON lines")
        summary.add_argument("--summarize", nargs="+", required=True, metavar="FILE")
        for row in summarize(summary.parse_args().summarize):
            print(json.dumps(row), flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--part", choices=("shared", "attn"), required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[6, 48])
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--world", type=int, default=4, help="attn: TP ranks")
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
        help="attn: no graphs or timing; eager launches of one side for ATT, "
        "each after a sync and TP barrier, printing per-kernel dispatch ordinals",
    )
    parser.add_argument(
        "--att-launches", type=int, default=3, help="eager launches for --att-dispatch"
    )
    args = parser.parse_args()
    only = "k2" if args.only_k2 else "regular" if args.only_regular else None
    if args.att_dispatch is not None and args.part != "attn":
        parser.error("--att-dispatch needs --part attn")
    for rows in args.rows:
        if args.part == "shared":
            result = bench_shared(rows, args.layers or 16, args.replays, args.trace)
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
            )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
