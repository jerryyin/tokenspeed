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

"""Time the served DeepSeek V4.1 decode round with and without
``--decode-monokernel`` on the checkpoint at TP4 or, with ``--tp 2``, TP2
(enablement numbers, not claims).

One headless TP4 (``--tp``) engine per mode (regular, then monokernel), built with the
end-to-end decode test's own construction
(``test/runtime/test_deepseek_v41_monokernel_decode.py`` ``engine_args``),
plus DSpark speculative decoding under forced acceptance (the serving
recipes' ``RECIPE_SYNTHETIC_ACCEPTANCE``, ``--synthetic-acceptance-length``,
greedy sampler) and decode CUDA graphs for 1, 2, 4 and 8 requests. Each
engine first generates the test's four prompts greedily (24 tokens);
the two engines' token ids are compared at the end (``agreement``), as the
decode test does (synthetic acceptance refuses output logprobs, so only the
ids).

Then, per context (ascending) and batch (``--batches``): a warm request of
the context's prompt puts its prefix in the prefix cache, and ``batch``
streamed requests of that prefix plus one distinct token each decode
``--new-tokens`` tokens together, ``--passes`` times. Prompts are nested
(each context's prompt is a prefix of the next one's), so a context only
prefills what the previous one did not. The requests share their cached
prefix pages (the global KV rows), which a served batch of distinct
conversations does not.

A decode round is the interval between two consecutive output chunks of a
request as the driver receives them (``Completion.chunk_times``; the engine
streams one chunk per round), the whole served round of graph-mode decode:
target verify + DSpark draft + synthetic acceptance + scheduling. The first
``--skip-rounds`` rounds after the first chunk are dropped. Per point the
JSON line holds the median [min, max] round (ms) over the pooled rounds of
all passes (``rounds`` of them), the mean round (decode span / rounds), and
the accepted length (completion tokens / verify rounds).

Run from the repository root under the host's GPU lease with the dev tree
first on ``PYTHONPATH``, for example:

    HIP_VISIBLE_DEVICES=4,5,6,7 \\
    PYTHONPATH=python:tokenspeed-kernel/python:tokenspeed-kernel-amd/python \\
    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/decode_step_bench.py \\
        --model /models/DeepSeek-V4.1-Flash-1017 --modes regular monokernel \\
        --contexts 65536 131072 262144 524288 --batches 1 2 4 8 --out steps.jsonl
    HIP_VISIBLE_DEVICES=6,7 \\
    PYTHONPATH=python:tokenspeed-kernel/python:tokenspeed-kernel-amd/python \\
    python tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/monokernel/decode_step_bench.py \\
        --model /models/DeepSeek-V4.1-Flash-1017 --tp 2 --modes regular monokernel \\
        --contexts 110000 --batches 1 2 4 8 --out steps-tp2.jsonl

``--summarize FILE...`` (no GPU) prints the agreement verdict and the off /
on / difference table of each such file and, for several files (runs on
fresh engines), the median [min, max] of the runs' medians per point. ``--acceptance 0`` serves real
DSpark acceptance instead, with output logprobs, so the agreement check
compares tokens and logprobs (forced acceptance draws its lengths at random,
so its tokens differ even between two runs of one engine). Importing the module starts nothing (no GPU, no engine).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import statistics
import sys
import time

# DECODE_STEP_BENCH_REPO: the checkout whose decode test builds the engines
# (default: the one holding this file, e.g. when the bench runs from a copy).
REPO = os.environ.get("DECODE_STEP_BENCH_REPO") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), *[".."] * 6))
TEST = os.path.join(REPO, "test", "runtime", "test_deepseek_v41_monokernel_decode.py")
# --stop-group-grace S: stop each engine by SIGTERM to its whole process group
# and wait up to S s for every rank to exit before the SIGKILL. Under
# rocprofv3 (profiling/prof.sh trace) the launcher's SIGTERM is taken by the
# profiler's own handler, so the ranks never get the launcher's stop and the
# driver's SIGKILL of the group lands while they hold their unwritten kernel
# traces; a SIGTERM to each rank lets its profiler write its CSV first.
STOP_GROUP_GRACE_S = 0.0


def _stop_group(self) -> None:
    import signal
    pgid = self.process.pid  # start_new_session: the launcher leads the group
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + STOP_GROUP_GRACE_S
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            break
        self.process.poll()
        time.sleep(0.5)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    self.process.wait()


def _decode_test(model: str):
    """The decode test module, imported with its model set (it skips at
    import without ``DSV41_MONOKERNEL_MODEL``)."""
    os.environ["DSV41_MONOKERNEL_MODEL"] = model
    spec = importlib.util.spec_from_file_location("_dsv41_mono_decode_test", TEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if STOP_GROUP_GRACE_S > 0:
        module.WireDriver._stop_process = _stop_group
    return module


def round_stats(chunk_times: list[float], skip: int) -> list[float]:
    """Decode round intervals (ms) of one request: consecutive chunk gaps
    after the first chunk (prefill) and ``skip`` more rounds."""
    t = chunk_times[1 + skip :]
    return [(b - a) * 1e3 for a, b in zip(t, t[1:])]


def _point(rounds: list[float], spans: list[tuple[float, int]], tokens, verifies):
    return {
        "rounds": len(rounds),
        "median_ms": statistics.median(rounds) if rounds else None,
        "min_ms": min(rounds) if rounds else None,
        "max_ms": max(rounds) if rounds else None,
        "mean_ms": (
            sum(s for s, _ in spans) / sum(n for _, n in spans) if rounds else None
        ),
        "accept_len": tokens / verifies if verifies else None,
    }


def run_mode(args, monokernel: bool, emit) -> None:
    test = _decode_test(args.model)
    graph = ["--cudagraph-capture-sizes", *map(str, sorted(set(args.batches)))]
    synthetic = args.acceptance > 0
    spec = {"method": "dspark", "num_speculative_tokens": args.spec_tokens}
    if synthetic:
        spec["synthetic_acceptance_length"] = args.acceptance
    spec = json.dumps(spec)
    # Synthetic acceptance refuses output logprobs (and draws its accepted
    # lengths at random, so its tokens differ run to run).
    server = test.engine_args(
        graph, monokernel, args.max_model_len, logprobs=not synthetic, tp=args.tp
    ) + [
        "--speculative-config",
        spec,
        "--sampling-backend",
        "greedy",
        *args.extra_args,
    ]
    mode = "monokernel" if monokernel else "regular"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    t0 = time.monotonic()
    with test.WireDriver(
        server, num_engines=1, routing="round_robin", startup_timeout_s=3600
    ) as driver:
        engines = driver.engines()
        emit({"mode": mode, "event": "started", "startup_s": time.monotonic() - t0,
              "engines": engines, "argv": server, "tp": args.tp})
        capacity = min(int(e.get("kv_cache_size_tokens") or 0) for e in engines)
        out = driver.generate(
            [test.generate_request(tokenizer.encode(p), test.GREEDY,
                                   return_logprob=not synthetic)
             for p in test.PROMPTS]
        )
        emit({"mode": mode, "event": "agreement",
              "acceptance": args.acceptance,
              "ids": [c.output_ids for c in out],
              "logprobs": [c.output_token_logprobs for c in out],
              "finish": [c.finish_reason for c in out]})
        rng = random.Random(args.seed)
        top = max(args.contexts)
        base = [rng.randrange(1000, 120000) for _ in range(top)]
        params = {"temperature": 0.0, "max_new_tokens": args.new_tokens,
                  "ignore_eos": True}
        for ctx in sorted(args.contexts):
            if time.monotonic() > args.deadline:
                emit({"mode": mode, "event": "deadline", "context": ctx})
                break
            prefix = base[: ctx - 1]
            tw = time.monotonic()
            warm = driver.generate([test.generate_request(
                prefix + [500], {"temperature": 0.0, "max_new_tokens": 1})])
            emit({"mode": mode, "event": "warm", "context": ctx,
                  "seconds": time.monotonic() - tw,
                  "finish": warm[0].finish_reason, "details": warm[0].finish_details})
            for batch in sorted(args.batches):
                if time.monotonic() > args.deadline:
                    emit({"mode": mode, "event": "deadline", "context": ctx,
                          "batch": batch})
                    break
                rounds, spans, tokens, verifies, failed = [], [], 0, 0, None
                for _ in range(args.passes):
                    reqs = [test.generate_request(prefix + [600 + i], params, stream=True)
                            for i in range(batch)]
                    try:
                        done = driver.generate(reqs)
                    except Exception as error:  # noqa: BLE001 - recorded
                        failed = repr(error)
                        break
                    if any(c.finish_reason != "length" for c in done):
                        failed = [(c.finish_reason, c.finish_details) for c in done]
                        break
                    r = round_stats(done[0].chunk_times, args.skip_rounds)
                    rounds += r
                    spans.append((sum(r), len(r)))
                    for c in done:
                        tokens += c.completion_tokens
                        verifies += c.spec_verify_ct or 0
                    cached = [c.cached_tokens for c in done]
                emit({"mode": mode, "event": "point", "context": ctx, "batch": batch,
                      "kv_capacity": capacity, "failed": failed,
                      "cached_tokens": None if failed else cached,
                      **_point(rounds, spans, tokens, verifies)})


def lp_verdict(a, b) -> str:
    """Equal, DIFFER, or n/a when neither engine returned logprobs."""
    if not any(a or []) and not any(b or []):
        return "n/a"
    return "equal" if a == b else "DIFFER"


def summarize(path: str) -> list[str]:
    """``--summarize``: the agreement verdict and one row a (context, batch)
    of the regular and monokernel points, with their difference."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    lines = [f"## {path}"]
    agree = {r["mode"]: r for r in rows if r.get("event") == "agreement"}
    if len(agree) == 2:
        a, b = agree["regular"], agree["monokernel"]
        lines.append(
            f"agreement (acceptance {a.get('acceptance')}): ids "
            f"{'equal' if a['ids'] == b['ids'] else 'DIFFER'}, logprobs "
            f"{lp_verdict(a.get('logprobs'), b.get('logprobs'))}"
            f" ({sum(map(len, a['ids']))} tokens)")
    pts = {(r["mode"], r["context"], r["batch"]): r for r in rows
           if r.get("event") == "point"}
    lines.append("| context | batch | regular ms median [min, max] (mean, n, AL) "
                 "| monokernel ms median [min, max] (mean, n, AL) | on - off median (mean) |")
    lines.append("|---|---|---|---|---|")

    def cell(p):
        if p is None:
            return "not run"
        if p["failed"] or p["median_ms"] is None:
            return f"FAILED {p['failed']}"
        return (f"{p['median_ms']:.2f} [{p['min_ms']:.2f}, {p['max_ms']:.2f}] "
                f"({p['mean_ms']:.2f}, {p['rounds']}, {p['accept_len']:.2f})")

    for ctx, batch in sorted({(c, b) for _, c, b in pts}):
        off, on = pts.get(("regular", ctx, batch)), pts.get(("monokernel", ctx, batch))
        diff = ""
        if off and on and off["median_ms"] and on["median_ms"] and not (
                off["failed"] or on["failed"]):
            diff = (f"{on['median_ms'] - off['median_ms']:+.2f} "
                    f"({on['mean_ms'] - off['mean_ms']:+.2f})")
        lines.append(f"| {ctx} | {batch} | {cell(off)} | {cell(on)} | {diff} |")
    return lines


def summarize_runs(paths: list) -> list[str]:
    """``--summarize`` of several files (one a run of both modes on fresh
    engines): per (context, batch), each mode's median [min, max] of the
    runs' median rounds, and the difference of those medians."""
    runs = {}
    for path in paths:
        for line in open(path):
            r = json.loads(line) if line.strip() else {}
            if r.get("event") == "point" and not r["failed"] and r["median_ms"]:
                key = (r["context"], r["batch"])
                runs.setdefault(key, {}).setdefault(r["mode"], []).append(
                    r["median_ms"])
    lines = [f"## {len(paths)} runs: median [min, max] of the run medians (ms)",
             "| context | batch | regular | monokernel | on - off |",
             "|---|---|---|---|---|"]

    def cell(v):
        if not v:
            return "not run", None
        m = statistics.median(v)
        return f"{m:.2f} [{min(v):.2f}, {max(v):.2f}] (n={len(v)})", m

    for key in sorted(runs):
        off, moff = cell(runs[key].get("regular"))
        on, mon = cell(runs[key].get("monokernel"))
        diff = f"{mon - moff:+.2f}" if moff is not None and mon is not None else ""
        lines.append(f"| {key[0]} | {key[1]} | {off} | {on} | {diff} |")
    return lines


def main() -> None:
    if "--summarize" in sys.argv[1:]:
        p = argparse.ArgumentParser(description="summarize decode_step_bench JSON lines")
        p.add_argument("--summarize", nargs="+", required=True, metavar="FILE")
        paths = p.parse_args().summarize
        for path in paths:
            print("\n".join(summarize(path)))
        if len(paths) > 1:
            print("\n".join(summarize_runs(paths)))
        return
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, choices=(2, 4), default=4,
                   help="the engines' tensor-parallel size (TP4 or TP2, the "
                        "layouts --decode-monokernel serves)")
    p.add_argument("--modes", nargs="+", choices=("regular", "monokernel"),
                   default=["regular", "monokernel"])
    p.add_argument("--contexts", nargs="+", type=int,
                   default=[65536, 131072, 262144, 524288])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--new-tokens", type=int, default=256)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--skip-rounds", type=int, default=2)
    p.add_argument("--spec-tokens", type=int, default=5)
    p.add_argument("--acceptance", type=float, help="synthetic acceptance "
                   "length; 0: real DSpark acceptance, logprobs compared too",
                   default=float(os.environ.get("RECIPE_SYNTHETIC_ACCEPTANCE", "3.51")))
    p.add_argument("--max-model-len", type=int, default=532480)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--minutes-per-mode", type=float, default=1e9,
                   help="stop starting new points this long after a mode's start")
    p.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[],
                   help="more engine arguments (last)")
    p.add_argument("--out", required=True)
    p.add_argument("--stop-group-grace", type=float, default=0.0,
                   help="stop each engine by SIGTERM to its process group, waiting "
                        "this many s for its ranks (a rocprofv3 trace of the ranks)")
    args = p.parse_args()
    global STOP_GROUP_GRACE_S
    STOP_GROUP_GRACE_S = args.stop_group_grace
    with open(args.out, "a") as f:
        def emit(row):
            row = {"time": time.time(), **row}
            print(json.dumps(row)[:2000], flush=True)
            f.write(json.dumps(row) + "\n")
            f.flush()

        for mode in args.modes:
            args.deadline = time.monotonic() + 60 * args.minutes_per_mode
            try:
                run_mode(args, mode == "monokernel", emit)
            except Exception as error:  # noqa: BLE001 - recorded, next mode
                emit({"mode": mode, "event": "failed", "error": repr(error)})


if __name__ == "__main__":
    main()
