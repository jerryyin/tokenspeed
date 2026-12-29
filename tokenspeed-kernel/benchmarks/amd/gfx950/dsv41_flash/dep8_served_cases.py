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

"""Write the DeepSeek V4.1 Flash DEP8 C=1024 served-shape suites.

Two sets of suites time each kernel area at the shapes DEP8 (attention DP 8,
experts EP 8, Gluon Petit) serves at C=1024 on gfx950:

- ``gfx950-dsv41-dep8-main-<area>.json`` (case files
  ``gfx950/dsv41_flash/dep8_main_<area>.json``) name main's registrations and
  make main's served calls (main's decode attention with the query's RoPE in
  its prologue and the fused q-norm SWA writer, the indexer with request
  metadata for the grouped scorer, the prefill op, the prepared MXFP8
  weights, the shifted mHC join, the BF16 wo_a and its quantize, the router
  GEMM and top-k), each case with a correctness check (``validation``) where
  the generator has a reference.
- ``gfx950-dsv41-dep8-final-<area>.json`` time the DEP8 final build's
  versions (the FP8 eight-wave decode attention on E4M3 rows, walk32, the
  FP8 prefill, the T2 grouped FP8 wo_a, the T6 seam, its router) with the
  parameters the final build's own generators read, for the final build's
  tree and, later, for the ports of those kernels onto main. Where the final
  build's own ``dep8_*`` case files already sit at the served rows (dense
  GEMM, mHC, wo_a, router) its suite reuses them and adds the served rows
  below. The attention and indexer areas' final suites are for the
  ports onto main (below): their cases carry ``validation``, which the
  final build's DSV4.1 attention and indexer generators refuse.
- The final suites of the decode and prefill indexer (``PORTED_AREAS``) are
  the cases of the indexer's port onto main (the walk32 / two-level path,
  prefill32 and their routes: this branch's
  ``gluon_dsv41_index_topk_walk32_gfx950`` and, with the forcing switch
  ``TOKENSPEED_DSV41_DECODE_INDEX`` / ``TOKENSPEED_DSV41_PREFILL_INDEX`` set
  to 1 in the bench's environment, ``gluon_dsv41_index_topk_gfx950``'s
  routed call; unset, outside a server, that call is main's path). The
  final build is not timed again, so those cases carry
  this branch's parameters: ``validation`` (main's reference, as their main
  twins) and, for decode, ``request_metadata`` (the call the runtime makes,
  so a call the route keeps on the one-level path runs main's grouped
  scorer). Each takes its main twin's seed: a case and its twin time the
  same inputs.
- The attention areas' final suites (``PORT_AREAS``) are for the ports onto
  main only (the final build is not timed again; its kept benchmarks give its
  times): each case pairs with its main twin by name (the served per-row
  contexts and the uniform context, the served SWA writer, main's fused
  q-norm launch writing E4M3 rows), carries ``validation`` (the FP8 kernels
  held to their tests' bound), and one variant a port tree can time beside
  them: #5091's FP8 prefill with the query rotated before the op and the
  output's RoPE launch after it (``-pr5091``, the op's Mix-pass call).

The served shapes (the C=1024 campaign's final hour ``r5-hours-h1``):
decode-only rows a rank p10/p50/p90 46/74/86, 6 query rows each (DSpark), the
graph each rank replays at the DP maximum, 71/82/95 rows; 72 decode rows
riding along in a prompt-carrying step; per-row contexts drawn from the
hour's decode-step distribution (below); top-k 512; window-only, ratio-1 and
ratio-2 attention layers; prompt-carrying ranks of about 32,400 prompt tokens
in chunks of at most 8,192 tokens after cached prefixes p25/p50/p75/p90/p99
24,832/67,328/133,376/238,080/597,760; decode GEMM rows graph rows x 6
(426/492/570) and the 32,768-token step budget.

Run ``python3 dep8_served_cases.py`` to write the files (into
``tokenspeed-kernel/benchmarks/amd`` beside this directory), ``--check`` to
compare them with what it writes, ``--final-generators DIR`` to check that
every parameter of the final suites' new cases is one the final build's
generators (``DIR``: its ``tokenspeed_kernel/benchmark/generators``) read,
``--routes`` to print the path this tree's indexer takes for each ported
case's call under the shape routes (``route_decisions``; it imports
TokenSpeed, so run it where the tree's packages import without a device,
e.g. under the toolkit's run_cpu_tests.sh CPU_TESTS_SCRIPT).

``main``'s selected attention is validated at the served tolerance
(``SERVED_TOLERANCE``, ``--no-served-tolerance`` for the generator's own
bound); ``--out DIR`` writes the files under ``DIR`` (its
``benchmarks/amd`` layout) instead of this tree, and ``--no-validation``
(with ``--out``) writes every case without its ``validation``, for timing
repetitions after a validated one; ``--shapes FILE`` (with ``--out``) writes
them at another hour's served shapes (``SHAPES_RULE``: rows, graph rows,
contexts, GEMM rows, edge rows; ``DENSE_MIX_M`` adds the dense GEMMs' further
prompt rows, eager, for a band screen of a prompt-row region table), each
suite's description naming FILE.

The ports of the final build's kernels onto main time the final-* suite of
their area on the port's tree with the area's forcing switches on
(``PORT_SWITCHES``; unset, a port runs only in its measured region;
``--port-switches AREA`` prints them as one ``VAR=VALUE ...`` line, e.g. for
``bench-lease.py --bench-env``; ``--main-switches AREA`` the same switches at
0, main's path at every shape), each case against its main-* twin:
``--pairs AREA`` prints every pair of case IDs (main, final; tab-separated,
the IDs as the case files hold them) and then each final case without a twin
(``final-only`` lines).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

AMD = Path(__file__).resolve().parents[2]
CASE_DIR = "gfx950/dsv41_flash"

# Per-row contexts: weighted quantiles at (k + 0.5) / N of r5-hours-h1's
# decode steps (each request's decode steps spread evenly over its prompt ..
# prompt + output, weighted by its output tokens: 112,781 requests, mean
# 173,158, P50 134,140, P90 375,883), N the rows of the case, by the toolkit's
# `tokenspeed/serving/e2e_decompose.py --decode-contexts
# r5-hours-h1/aiperf/profile_export.jsonl --decode-context-quantiles N`.
SERVED_CONTEXTS = {
    46: [3109, 3652, 4499, 27203, 35680, 42621, 48434, 54308, 59813, 65025, 70166, 74930, 79947, 85144, 89807, 94455, 99421, 104215, 109414, 114545, 119756, 125688, 131430, 136698, 141792, 147537, 153433, 159309, 165339, 171579, 177876, 185540, 193005, 201610, 211882, 223409, 236227, 252032, 271389, 295274, 338571, 379800, 438656, 508242, 585680, 727756],
    72: [3011, 3356, 3707, 4126, 8888, 27327, 32801, 37713, 42130, 45837, 49683, 53431, 57054, 60456, 63884, 67124, 70383, 73467, 76598, 79742, 83017, 86309, 89233, 92126, 95248, 98439, 101541, 104569, 107826, 111116, 114478, 117782, 121335, 125143, 128714, 132447, 135748, 138983, 142295, 145941, 149727, 153515, 157209, 161094, 164904, 168756, 172913, 176875, 181325, 186544, 191211, 196221, 202017, 208739, 215206, 222909, 230785, 239667, 249853, 261972, 274439, 289128, 311388, 341059, 368172, 397226, 437804, 484725, 524605, 577090, 654741, 770399],
    74: [3006, 3342, 3683, 4074, 7477, 26733, 31367, 36777, 41078, 44949, 48597, 52333, 55825, 59235, 62554, 65741, 68982, 72037, 74930, 78105, 81203, 84423, 87466, 90273, 93129, 96264, 99284, 102326, 105287, 108550, 111689, 114945, 118176, 121706, 125388, 128862, 132494, 135702, 138860, 142067, 145571, 149297, 152947, 156588, 160316, 163999, 167736, 171760, 175666, 179680, 184701, 189378, 194048, 199298, 205734, 211882, 218523, 226585, 234210, 243385, 253749, 266239, 278692, 294421, 318838, 346871, 373476, 403727, 444537, 489271, 528447, 580756, 657977, 772150],
    86: [2956, 3272, 3562, 3867, 4322, 10145, 27044, 31079, 36016, 39747, 43332, 46313, 49547, 52734, 55745, 58688, 61545, 64338, 67089, 69838, 72439, 74930, 77691, 80295, 83055, 85821, 88334, 90765, 93199, 95887, 98545, 101160, 103661, 106323, 109167, 111843, 114653, 117443, 120258, 123535, 126585, 129641, 132740, 135484, 138215, 140888, 143781, 146968, 150106, 153295, 156428, 159605, 162831, 166032, 169276, 172774, 176116, 179571, 183863, 188041, 191952, 196153, 200928, 206649, 211882, 217581, 224296, 230870, 238269, 246383, 255696, 266542, 277117, 289734, 308078, 333772, 355791, 377902, 405114, 440261, 481031, 514354, 549850, 605759, 674354, 781270],
}  # fmt: skip
# The rank-mean context's p50 (r5-hours-h1's avg_seq_len, time-weighted): the
# one context of a uniform case.
UNIFORM_CONTEXT = 173948
# Decode-only rows a rank and the graph rows every rank replays (DP max):
# p50, p90, p10; and the decode rows riding along a prompt-carrying step.
DECODE_ROWS = (("p50", 74, 82), ("p90", 86, 95), ("p10", 46, 71))
MIX_DECODE_ROWS = 72
Q_LEN = 6
RATIOS = (0, 1, 2)
DSV41_COMMON = {
    "model_profile": "dsv41_flash_tp4",
    "local_heads": 64,
    "swa_window": 128,
    "index_topk": 512,
    "index_heads": 32,
    "candidate_block_size": 8,
    "candidate_topk_blocks": 2048,
}
# A prompt-carrying rank's prefill batches ("PREFIX:TOKENS", in order): P1 the
# largest rank (~32,400 tokens) as four capped chunks after the chunk-start
# quartiles and p90; P2 the same budget as six chunks (the median request
# count) mixing capped chunks with short tails, one after the p99 prefix; P3
# the p99 prefix's chunk alone.
PREFILL_WINDOWS = {
    "p1": "24832:8192,67328:8192,133376:8192,238080:7824",
    "p2": "67328:8192,24832:8192,133376:8192,0:3000,238080:2500,597760:2324",
    "p3": "597760:8192",
}
PREFILL_CHUNK_STARTS = (24832, 67328, 133376, 238080, 597760)
PREFILL_CHUNK = 8192
# Decode GEMM rows: graph rows x 6 at p10/p50/p90; the prompt-carrying step's
# largest rank: the 32,768-token budget.
DECODE_M = (426, 492, 570)
MIX_M = 32768
# The dense GEMMs' further prompt rows (eager, beside MIX_M, for the
# projections timed at prompt rows): none here; a --shapes file's DENSE_MIX_M
# times a band of prompt-carrying calls (a region table's band screen).
DENSE_MIX_M = ()
# The final build's dep8_dense.json rows (reused there; main times the same).
F_DENSE_DECODE_M = (320, 375, 384, 420, 450, 500, 504, 576, 600, 672, 768)
F_DENSE_MIX_M = (22408, 31083)
PROJECTIONS = (
    ("wq_a_wkv", 1792, 5120, True),
    ("wq_b", 32768, 1280, True),
    ("idx_wq_b", 4096, 1280, True),
    ("wo_b", 5120, 8192, True),
    ("shared_gate_up", 4608, 5120, True),
    ("shared_down", 5120, 2304, True),
    ("engram_wkv", 25600, 6144, False),
    ("dspark_context_wkv", 1536, 5120, False),
    ("dspark_main_proj", 5120, 15360, False),
)
MHC_DECODE_M = (384, 426, 450, 492, 504, 570, 592, 600, 768)
MHC_MIX_M = (2048, 4096, 8192, 16384, 22408, 32768)
WO_A_DECODE_M = (384, 426, 450, 492, 504, 570, 600)
WO_A_MIX_M = (22408, 31083, 32768)
ROUTER_M = (64, 128, 256, 384, 426, 450, 492, 504, 570, 600, 768, 1024)
ROUTER_MIX_M = (22408, 32768)
# The served arena's SWA page stride (the final build's dep8_decode.json
# writer cases): V4.1 rows and E4M3 rows.
SWA_PAGE_STRIDE = {"v41": 1612800, "e4m3": 1515520}
TIMER = {
    "eager_warmup_iterations": 5,
    "replay_warmup_iterations": 3,
    "measurement_blocks": 30,
}
POLICY = {"max_regression_relative": 0.05, "max_regression_absolute_us": 1.0}
# The switches that force a port of the final build's kernels onto main on at
# every shape (by default each runs in its measured region), by area: the
# MXFP8 dense GEMM's DEP8 tables (T1b) with its LDS-staged scales (T1c), scale
# chunks (T5a, the final build's 8) and the 256x256 tile's descriptor walk
# and quadrant stores (T5b).
PORT_SWITCHES = {
    "dense-gemm": ("TOKENSPEED_DSV41_MXFP8_DEP8=1",),
    # The indexer's ports, by their forcing switches (the edge suites below
    # time main's call with each at 0 and the port's with it at 1).
    "decode-indexer": ("TOKENSPEED_DSV41_DECODE_INDEX=1",),
    "prefill-indexer": ("TOKENSPEED_DSV41_PREFILL_INDEX=1",),
}
# The same switches at 0: main's path at every shape, the side main's call is
# timed with beside the port's.
MAIN_SWITCHES = {
    area: tuple(switch.split("=", 1)[0] + "=0" for switch in switches)
    for area, switches in PORT_SWITCHES.items()
}
VALIDATE = {"runs": 1}
# The served tolerance of the selected attention (r2-kref): main's kernel at
# the served 64-head shapes rounds P to BF16 before its FP32 sums and differs
# from the FP32 gather-softmax reference by up to 4 BF16 ulps (0.031) on at
# most 472 of 9-17M elements, so the generator's own BF16 bound (atol 0.004,
# rtol 0.008, set at 16 heads and short rows) fails every served case; at
# atol 0.0625 / rtol 0.016 each of the 24 passed 5 of 5 repetitions. The
# MXFP8-output attention (the wo_a epilogue) adds one E4M3 rounding of a
# 32-element block, up to amax / 14 (0.125 observed at amax near 2): atol
# 0.25 / rtol 0.075 passed its 9 cases 5 of 5.
SERVED_TOLERANCE = {
    "bf16": {"runs": 1, "atol": 0.0625, "rtol": 0.016},
    "mxfp8": {"runs": 1, "atol": 0.25, "rtol": 0.075},
}
_SERVED = {"on": True}


def attention_validation(kind: str) -> dict:
    """The selected-attention cases' validation: SERVED_TOLERANCE[kind], or
    VALIDATE (the generator's own bound) under --no-served-tolerance."""
    return dict(SERVED_TOLERANCE[kind]) if _SERVED["on"] else VALIDATE


class Cases:
    """One case file's cases, ids unique, seeds assigned in order."""

    def __init__(self, prefix: str, seed: int, common: dict | None = None):
        self.prefix = prefix
        self.seed = seed
        self.common = common
        self.cases: list[dict] = []

    def add(
        self, family, mode, name, parameters, registration=None, timing=None, seed=None
    ):
        definition = {"family": family, "mode": mode, "parameters": parameters}
        if registration is not None:
            definition["registration"] = registration
        if timing is not None:
            definition["timing_mode"] = timing
        definition["cold_cache"] = True
        definition["seed"] = self.seed + len(self.cases) if seed is None else seed
        self.cases.append(
            {
                "id": f"{self.prefix}.{mode}/{name}",
                "comparison_epoch": 1,
                "definition": definition,
                "policy": POLICY,
            }
        )

    def text(self) -> str:
        head = {"schema_version": 1}
        if self.common is not None:
            head["common_parameters"] = self.common
        lines = ["{", '  "schema_version": 1,']
        if self.common is not None:
            lines.append('  "common_parameters": ' + json.dumps(self.common) + ",")
        lines.append('  "cases": [')
        body = [f"    {json.dumps(case)}" for case in self.cases]
        lines.append(",\n".join(body))
        lines += ["  ]", "}"]
        return "\n".join(lines) + "\n"


def suite_text(area: str, side: str, description: str, case_files) -> str:
    suite = {
        "schema_version": 1,
        "suite_id": f"amd-gfx950-dsv41-dep8-{side}-{area}",
        "description": description,
        "environment": {"vendor": "amd", "arch": "9.5"},
        "timer": TIMER,
        "min_regression_absolute_us": 1.0,
        "cases": [],
        "case_files": [f"{CASE_DIR}/{name}.json" for name in case_files],
    }
    if _SHAPES["note"]:
        suite["description"] += " " + _SHAPES["note"]
    return json.dumps(suite, indent=2) + "\n"


# ----------------------------------------------------------------- --shapes

# The served shapes a --shapes FILE replaces (SHAPES_RULE), by module
# constant, with the kind each value must have.
SHAPE_KEYS = {
    "DECODE_ROWS": "rowsets",
    "MIX_DECODE_ROWS": "int",
    "SERVED_CONTEXTS": "contexts",
    "UNIFORM_CONTEXT": "int",
    "PREFILL_WINDOWS": "windows",
    "DECODE_M": "ints",
    "MIX_M": "int",
    "DENSE_MIX_M": "ints",
    "MHC_DECODE_M": "ints",
    "WO_A_DECODE_M": "ints",
    "ROUTER_M": "ints",
    "EDGE_DECODE_REQUESTS": "ints",
    "EDGE_DENSE_M": "ints",
}
SHAPES_RULE = (
    '--shapes FILE (with --out): FILE is JSON {"name": NAME, "source": '
    "TEXT, KEY: VALUE, ...}, each KEY one of SHAPE_KEYS, whose module "
    "constant VALUE replaces before any file is written: DECODE_ROWS a list "
    "of [label, rows a rank, graph rows] (graph >= rows), SERVED_CONTEXTS "
    "{rows: [rows contexts]} in place of the module's lists (one "
    "distribution's quantiles: a rows count without a list takes "
    "served_contexts' interpolation over FILE's lists), PREFILL_WINDOWS {label: \"PREFIX:TOKENS,...\"}, "
    "the others a positive integer or a list of them (case rows, kept in "
    "the order given). A key outside SHAPE_KEYS, a value of the wrong kind "
    "or a missing name or source is a usage error. Every suite's description "
    "then ends in the note 'Shapes: NAME (SOURCE; --shapes FILE, SHA-256 "
    "...)', so a suite names the shapes it times; without --shapes nothing "
    "changes."
)
_SHAPES = {"note": ""}


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_shapes(path: Path) -> dict:
    """SHAPES_RULE: FILE's checked constants (ValueError on a bad FILE)."""
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a JSON object")
    for key in ("name", "source"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise ValueError(f"{path}: no {key!r} (a non-empty string)")
    out = {}
    for key, value in data.items():
        if key in ("name", "source"):
            continue
        kind = SHAPE_KEYS.get(key)
        if kind is None:
            raise ValueError(f"{path}: {key!r} is not one of {sorted(SHAPE_KEYS)}")
        ok = False
        if kind == "int":
            ok = _positive_int(value)
        elif kind == "ints":
            ok = isinstance(value, list) and value and all(map(_positive_int, value))
            value = tuple(value)
        elif kind == "rowsets":
            ok = (
                isinstance(value, list)
                and value
                and all(
                    isinstance(r, list)
                    and len(r) == 3
                    and isinstance(r[0], str)
                    and _positive_int(r[1])
                    and _positive_int(r[2])
                    and r[2] >= r[1]
                    for r in value
                )
            )
            value = tuple(tuple(r) for r in value) if ok else value
        elif kind == "contexts":
            ok = isinstance(value, dict) and all(
                k.isdigit()
                and isinstance(v, list)
                and len(v) == int(k)
                and all(map(_positive_int, v))
                for k, v in value.items()
            )
            value = {int(k): list(v) for k, v in value.items()} if ok else value
        elif kind == "windows":
            ok = isinstance(value, dict) and all(
                isinstance(v, str)
                and v
                and all(
                    len(p.split(":")) == 2 and all(x.isdigit() for x in p.split(":"))
                    for p in v.split(",")
                )
                for v in value.values()
            )
        if not ok:
            raise ValueError(f"{path}: {key!r} is not a valid {kind} value: {value!r}")
        out[key] = value
    sha = hashlib.sha256(raw).hexdigest()
    out["_note"] = (
        f"Shapes: {data['name']} ({data['source']}; --shapes {path.name}, "
        f"SHA-256 {sha})."
    )
    return out


def apply_shapes(shapes: dict) -> None:
    """Replace the module's served-shape constants with load_shapes' values."""
    module = globals()
    for key, value in shapes.items():
        if key == "_note":
            _SHAPES["note"] = value
        else:
            module[key] = value


def contexts(rows: int) -> str:
    """``rows`` per-row contexts as a comma list: SERVED_CONTEXTS' list for
    ``rows``, else served_contexts' interpolation (a --shapes file's row
    counts)."""
    return ",".join(str(c) for c in served_contexts(rows))


def ratio_name(ratio: int) -> str:
    return "swa" if ratio == 0 else f"csa{ratio}"


# ----------------------------------------------------------------- areas


def decode_attention(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 9100, DSV41_COMMON)
    main = side == "main"
    rows = [(n, b, g) for n, b, g in DECODE_ROWS] + [("mix", MIX_DECODE_ROWS, None)]
    for name, batch, graph in rows:
        context_modes = (("served", {"context_lengths": contexts(batch)}),)
        context_modes += (("uniform", {"context_length": UNIFORM_CONTEXT}),)
        for ratio in RATIOS:
            for ctx_name, ctx in context_modes:
                shape = {"batch": batch, "q_len_per_req": Q_LEN, **ctx}
                if graph is not None:
                    shape["graph_batch"] = graph
                label = (
                    f"{name}-b{batch}-"
                    + (f"g{graph}-" if graph else "eager-")
                    + f"{ratio_name(ratio)}-{ctx_name}"
                )
                timing = None if graph else "eager"
                if main:
                    cases.add(
                        "attention", "dsv41_selected_attention", label,
                        {**shape, "compress_ratio": ratio, "output_rope": True,
                         "query_rope": "prologue",
                         "validation": attention_validation("bf16")},
                        "gluon_dsv41_selected_attention_rope_gfx950", timing,
                    )  # fmt: skip
                else:
                    # The final build's served decode attention: the FP8
                    # eight-wave kernel over E4M3 rows (its early loads are
                    # the kernel's own).
                    cases.add(
                        "attention", "dsv41_selected_attention", label,
                        {**shape, "compress_ratio": ratio, "output_rope": True,
                         "query_rope": "fused", "cache_format": "e4m3",
                         "validation": VALIDATE},
                        "gluon_dsv41_selected_attention_qo_rope_gfx950", timing,
                    )  # fmt: skip
        launched = (graph or batch) * Q_LEN
        live = batch * Q_LEN
        label = f"{name}-rows{launched}-live{live}"
        timing = None if graph else "eager"
        # The SWA rows' writer: main's fused q-norm launch, which writes the
        # E4M3 rows too where the backend's SWA format is theirs (the final
        # build wrote them with swa_rope_scatter, a launch main folds into
        # the q norm); and the q norm's share of it, the same on both sides.
        cache_format = {} if main else {"cache_format": "e4m3"}
        cases.add(
            "attention", "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
            f"writer-{label}",
            {"rows": launched, "live_rows": live, **cache_format,
             "page_stride": SWA_PAGE_STRIDE["v41" if main else "e4m3"],
             "validation": VALIDATE},
            "triton_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter", timing,
        )  # fmt: skip
        cases.add(
            "attention", "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
            f"q-norm-{label}",
            {"rows": launched, "live_rows": live, "part": "q_norm"},
            "triton_rmsnorm_fp8_group32_ue8m0", timing,
        )  # fmt: skip
    return cases


def prefill_attention(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 9300, DSV41_COMMON)
    main = side == "main"
    for window, requests in PREFILL_WINDOWS.items():
        for ratio in RATIOS:
            label = f"{window}-{ratio_name(ratio)}"
            if main:
                cases.add(
                    "attention", "dsv41_dense_prefill", label,
                    {"requests": requests, "compress_ratio": ratio,
                     "kv_dtype": "bf16", "selection": "shared",
                     "qo_rope": "op_mixed", "validation": VALIDATE},
                    "gluon_dsv41_selected_prefill_attention_rope_gfx950", "eager",
                )  # fmt: skip
            else:
                # The final build's: the FP8 kernel with both RoPEs fused.
                cases.add(
                    "attention", "dsv41_dense_prefill", label,
                    {"requests": requests, "compress_ratio": ratio,
                     "kv_dtype": "fp8", "selection": "shared", "qo_rope": "fused",
                     "validation": VALIDATE},
                    "gluon_dsv41_selected_attention_qo_rope_gfx950", "eager",
                )  # fmt: skip
                # #5091's op with the query rotated before it (a Mix pass):
                # the FP8 kernel, then the output's RoPE launch.
                cases.add(
                    "attention", "dsv41_dense_prefill", f"{label}-pr5091",
                    {"requests": requests, "compress_ratio": ratio,
                     "kv_dtype": "fp8", "selection": "shared",
                     "qo_rope": "op_mixed", "validation": VALIDATE},
                    "gluon_dsv41_selected_prefill_attention_rope_gfx950", "eager",
                )  # fmt: skip
        for ratio in (1, 2):
            gather = (
                {"out_dtype": "bf16"} if main
                else {"out_dtype": "fp8", "cache_format": "e4m3"}
            )  # fmt: skip
            cases.add(
                "attention", "dsv41_cache_gather",
                f"history-{window}-{ratio_name(ratio)}",
                {"requests": requests, "compress_ratio": ratio, **gather},
                "triton_dsv41_cache_gather", "eager",
            )  # fmt: skip
    return cases


def _index_kinds():
    return (
        ("full", 2, "full", 8192),
        ("full-candidates", 1, "full_candidates", 16384),
        ("reindex", 1, "reindex", 16384),
    )


# Areas whose final suites time the port of the final build's kernels onto
# main (this branch's parameters; see the module docstring).
PORTED_AREAS = ("decode-indexer", "prefill-indexer")
# Parameters the ported areas' final cases take that the final build's
# generators do not read.
PORT_PARAMETERS = {"request_metadata"}


def decode_indexer(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 9500, DSV41_COMMON)
    main = side == "main"
    shape = 0  # the main twin's index: its seed
    registrations = (
        (("", "gluon_dsv41_index_topk_gfx950"),)
        if main
        else (
            ("", "gluon_dsv41_index_topk_gfx950"),
            ("-walk32", "gluon_dsv41_index_topk_walk32_gfx950"),
        )
    )
    for name, batch, _graph in DECODE_ROWS:
        for ctx_name, ctx in (
            ("served", {"context_lengths": contexts(batch)}),
            ("uniform", {"context_length": UNIFORM_CONTEXT}),
        ):
            for kind, ratio, selection, table_pages in _index_kinds():
                for suffix, registration in registrations:
                    parameters = {
                        "batch": batch, "q_len_per_req": Q_LEN, **ctx,
                        "compress_ratio": ratio, "selection": selection,
                        "table_pages": table_pages, "query_chunk_size": 256,
                        "request_metadata": True, "validation": VALIDATE,
                    }  # fmt: skip
                    cases.add(
                        "attention", "dsv41_index_topk",
                        f"decode-{kind}-{ratio_name(ratio)}-{name}-b{batch}-"
                        f"t{Q_LEN}-{ctx_name}{suffix}",
                        parameters, registration, seed=cases.seed + shape,
                    )  # fmt: skip
                shape += 1
    if main:
        # The p50 rows without the request metadata: every row scored alone.
        for kind, ratio, selection, table_pages in _index_kinds():
            cases.add(
                "attention", "dsv41_index_topk",
                f"decode-{kind}-{ratio_name(ratio)}-p50-b74-t6-served-ungrouped",
                {"batch": 74, "q_len_per_req": Q_LEN,
                 "context_lengths": contexts(74), "compress_ratio": ratio,
                 "selection": selection, "table_pages": table_pages,
                 "query_chunk_size": 256, "validation": VALIDATE},
                "gluon_dsv41_index_topk_gfx950",
            )  # fmt: skip
    return cases


def prefill_indexer(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 9700, DSV41_COMMON)
    main = side == "main"
    for start in PREFILL_CHUNK_STARTS:
        context = start + PREFILL_CHUNK
        for kind, ratio, selection, _ in _index_kinds():
            parameters = {
                "batch": 1, "q_len_per_req": PREFILL_CHUNK,
                "context_lengths": str(context), "compress_ratio": ratio,
                "selection": selection,
                "table_pages": -(-(context // ratio) // 64),
                "query_chunk_size": PREFILL_CHUNK, "shared_table": True,
            }  # fmt: skip
            parameters["validation"] = {"runs": 1, "query_rows": 64}
            cases.add(
                "attention", "dsv41_index_topk",
                f"prefill-{kind}-{ratio_name(ratio)}-c{PREFILL_CHUNK}-s{start}",
                parameters, "gluon_dsv41_index_topk_gfx950", "eager",
            )  # fmt: skip
    return cases


def dense_gemm(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 9900)
    main = side == "main"
    for name, n, k, mix in PROJECTIONS:
        rows = [(m, None) for m in DECODE_M] + ([(MIX_M, "eager")] if mix else [])
        rows += [(m, "eager") for m in DENSE_MIX_M if mix and m != MIX_M]
        if main:
            rows = [(m, None) for m in F_DENSE_DECODE_M] + rows
            rows += [(m, None) for m in F_DENSE_MIX_M] if mix else []
        for m, timing in sorted(rows, key=lambda r: (r[0], r[1] or "")):
            parameters = {
                "M": m, "N": n, "K": k, "quant": "mxfp8",
                "block_size": [[1, 32]], "out_dtype": "bfloat16",
                "validation": VALIDATE,
            }  # fmt: skip
            if main:
                parameters["weight_preparation"] = "served"
            cases.add(
                "gemm", "mm",
                f"{name}-m{m}-n{n}-k{k}-mxfp8" + ("-eager" if timing else ""),
                parameters, None, timing,
            )  # fmt: skip
    router = [(m, None) for m in DECODE_M] + [(MIX_M, "eager")]
    if main:
        router = [(m, None) for m in (48, 64) + F_DENSE_DECODE_M + F_DENSE_MIX_M]
        router += [(m, None) for m in DECODE_M] + [(MIX_M, "eager")]
    for m, timing in sorted(router):
        cases.add(
            "gemm", "dsv4_linear_fp32",
            f"router-m{m}-n384-k5120" + ("-eager" if timing else ""),
            {"M": m, "N": 384, "K": 5120, "dtype": "bfloat16",
             "validation": VALIDATE},
            None, timing,
        )  # fmt: skip
    return cases


MHC_COMMON = {
    "model_profile": "dsv41_flash_tp4",
    "hc_mult": 4,
    "hidden_size": 5120,
    "dtype": "bfloat16",
    "sinkhorn_iters": 20,
    "rms_eps": 1e-20,
    "hc_eps": 1e-06,
}


def mhc(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 10100, MHC_COMMON)
    main = side == "main"
    rows = [(m, None) for m in MHC_DECODE_M] + [(m, "eager") for m in MHC_MIX_M]
    if not main:
        # dep8_mhc_seam.json (reused) holds the rows it already times.
        rows = [(m, None) for m in DECODE_M] + [(MIX_M, "eager")]
    for consumer in ("attention", "ffn"):
        for m, timing in rows:
            parameters = {"tokens": m, "consumer": consumer, "repeats": 1}
            if main:
                # main's shifted join serves these rows but 1,537-4,095
                # (the unfused seam there).
                if not 1536 < m < 4096:
                    parameters["seam"] = "shifted"
            else:
                parameters["fused_input"] = True
            parameters["validation"] = VALIDATE
            cases.add(
                "residual", "mhc_seam",
                f"{consumer}-t{m}" + ("-eager" if timing else ""),
                parameters, None, timing,
            )  # fmt: skip
    return cases


def _projection_attention(batch, graph, ratio):
    return {
        **DSV41_COMMON, "batch": batch, "q_len_per_req": Q_LEN,
        "context_lengths": contexts(batch), "graph_batch": graph,
        "compress_ratio": ratio, "output_rope": True,
        "query_rope": "prologue", "cache_format": "e4m3",
    }  # fmt: skip


def prompt_chain(config: Path) -> dict[str, str]:
    """EXPERIMENT: keep the first three P1 chunks and vary its last tail."""
    ratios = _target_ratios(config)
    cases = Cases("dsv41_flash.EXPERIMENT", 14000)
    prefix, _ = PREFILL_WINDOWS["p1"].rsplit(":", 1)
    for rows in (32400, MIX_M - 1, MIX_M):
        requests = f"{prefix}:{rows - 3 * PREFILL_CHUNK}"
        for projection, n, k, _ in PROJECTIONS:
            if projection not in ("wq_b", "wo_b", "wq_a_wkv"):
                continue
            for ratio in RATIOS:
                seed = cases.seed + len(cases.cases)
                for cold in (False, True):
                    for end in ("producer", "consumer"):
                        cases.add(
                            "gemm",
                            "dsv41_prompt_chain",
                            f"{projection}-m{rows}-{ratio_name(ratio)}-{end}-{'cold' if cold else 'warm'}",
                            {
                                **DSV41_COMMON,
                                "requests": requests,
                                "compress_ratio": ratio,
                                "layer": ratios.index(ratio),
                                "projection": projection,
                                "N": n,
                                "K": k,
                                "endpoint": end,
                                "swa_page_stride": SWA_PAGE_STRIDE["e4m3"],
                                "validation": VALIDATE,
                            },
                            timing="eager",
                            seed=seed,
                        )
                        cases.cases[-1]["definition"]["cold_cache"] = cold
    name = "dep8_prompt_chain"
    return {
        f"{CASE_DIR}/{name}.json": cases.text(),
        "gfx950-dsv41-dep8-prompt-chain.json": suite_text(
            "prompt-chain",
            "experiment",
            "EXPERIMENT: paired prompt stores through consumption.",
            (name,),
        ),
    }


def _chain_batches(coverage):
    if coverage:
        # Minima, both neighbors of the old partial, just below full and
        # the smaller graph's maximum on the larger graph. Full batches
        # are eager peers only, also used to seed changing-mask tests.
        for graph, batches in ((78, (25, 52, 54, 71, 77)), (71, (24, 45, 47, 70))):
            for batch in batches:
                yield graph, batch, None
            yield graph, graph, "eager"
        return
    graphs = (78, 71, *[g for g in range(72, 86) if g != 78], 70, 86, 99, 25, 106)
    for graph in graphs:
        for batch in (min(graph - 1, 46 if graph == 71 else 53), graph):
            yield graph, batch, None


def _wo_b_batches():
    # Reuse both historical mask sets. Time an unpadded eager peer
    # independently of each graph, including the two bypass probes.
    batches = list(_chain_batches(False)) + list(_chain_batches(True))
    for graph in (
        71,
        78,
        81,
        85,
        *[i for i in range(70, 87) if i not in (71, 78, 81, 85)],
    ):
        live = sorted({b for g, b, _ in batches if g == graph})
        for batch in live:
            yield graph, batch, None
        yield graph, graph, "eager"


def _target_ratios(config):
    model = json.loads(config.read_text())["text_config"]
    ratios = model["compress_ratios"][: model["num_hidden_layers"]]
    if [ratios.count(r) for r in (0, 2, 1)] != [2, 18, 20] or len(ratios) != 40:
        raise ValueError("expected the 40 Flash target layers")
    return ratios


def decode_chain(
    config: Path, *, coverage: bool = False, wo_b: bool = False
) -> dict[str, str]:
    """Extend the final wo_a cases separately so historical suites stay identical."""
    ratios = _target_ratios(config)
    cases = Cases("dsv41_flash.dep8experiment", 13000 if coverage else 12000)
    sources = ("checkpoint",) if coverage else ("generated", "checkpoint")
    if wo_b:
        cases = Cases("dsv41_flash.EXPERIMENT", 15000)
        sources = ("checkpoint",)
    seeds = {}
    for graph, batch, timing in (_wo_b_batches() if wo_b else _chain_batches(coverage)):
        for ratio in RATIOS:
            layers = [i for i, r in enumerate(ratios) if r == ratio]
            shape = _projection_attention(batch, graph, ratio)
            for source in sources:
                seed = cases.seed + len(cases.cases)
                if wo_b:
                    seed = seeds.setdefault((graph, batch, ratio), seed)
                for cold in (False, True):
                    label = f"m{graph*Q_LEN}-b{batch}-{ratio_name(ratio)}-{source}-{'cold' if cold else 'warm'}"
                    if timing:
                        label = f"{timing}-{label}"
                    cases.add(
                        "gemm",
                        "dsv41_wo_b_chain" if wo_b else "dsv41_decode_chain",
                        label,
                        {
                            **shape,
                            "mxfp8_out": True,
                            "weights": source,
                            "layer": (layers if source == "checkpoint" else layers[0]),
                            "validation": VALIDATE,
                        },
                        timing=timing,
                        seed=seed,
                    )
                    cases.cases[-1]["definition"]["cold_cache"] = cold
    name = "dep8_wo_b_chain" if wo_b else "dep8_final_wo_a_chain"
    suite = json.loads(
        suite_text(
            "wo-b-chain" if wo_b else "wo-a-chain",
            "experiment" if wo_b else "final",
            "EXPERIMENT: selected attention through the FFN mHC join.",
            (name,),
        )
    )
    suite["timer"]["replay_warmup_iterations"] = 5
    return {
        f"{CASE_DIR}/{name}.json": cases.text(),
        (
            "gfx950-dsv41-dep8-decode-chain.json"
            if wo_b
            else "gfx950-dsv41-dep8-final-wo-a-chain.json"
        ): json.dumps(suite, indent=2)
        + "\n",
    }


def wo_a(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 10300)
    main = side == "main"
    if not main:
        return wo_a_port(cases)
    rows = [(m, None) for m in WO_A_DECODE_M] + [(m, "eager") for m in WO_A_MIX_M]
    for m, timing in rows:
        suffix = "-eager" if timing else ""
        if main:
            cases.add(
                "gemm", "grouped_bf16_projection",
                f"wo_a-g8-m{m}-n1024-k4096{suffix}",
                {"groups": 8, "M": m, "N": 1024, "K": 4096,
                 "x_token_stride": 32768, "dtype": "bfloat16",
                 "form": "registered", "quantize_output": False,
                 "validation": VALIDATE},
                None, timing,
            )  # fmt: skip
            cases.add(
                "quantization", "fp8_with_scale",
                f"wo_b_input-m{m}-k8192{suffix}",
                {"M": m, "K": 8192, "granularity": "token_group",
                 "group_size": 32, "scale_encoding": "ue8m0",
                 "dtype": "bfloat16", "validation": VALIDATE},
                None, timing,
            )  # fmt: skip
    return cases


def wo_a_port(cases: Cases) -> Cases:
    """T2 ported onto main: at the decode rows main's grouped MXFP8 GEMM at
    eight groups, whose epilogue writes wo_b's input, and the served decode
    attention over E4M3 rows (FP8 attention) that writes its group-32 MXFP8
    input in its own epilogue (the eight-wave kernel's, where a row runs in
    one split: main's MXFP8-output call, ``-mxfp8``), each beside the same
    call with its BF16 output (``-e4m3``: their difference is the
    epilogue's cost). The model runs the pair inside WO_A_MXFP8_REGIONS
    (TOKENSPEED_DSV41_WO_A_MXFP8). The Mix rows keep main's BF16 path (the
    MXFP8 path is decode-only), so they have no case."""
    for m in WO_A_DECODE_M:
        cases.add(
            "gemm", "grouped_mxfp8_projection_fp8",
            f"wo_a-g8-m{m}-n1024-k4096",
            {"groups": 8, "M": m, "N": 1024, "K": 4096, "validation": VALIDATE},
        )  # fmt: skip
    # DSV41_COMMON in each case: the file's GEMM cases take no model profile.
    for name, batch, graph in DECODE_ROWS:
        for ratio in RATIOS:
            shape = _projection_attention(batch, graph, ratio)
            label = f"{name}-b{batch}-g{graph}-{ratio_name(ratio)}-served"
            cases.add(
                "attention", "dsv41_selected_attention", f"{label}-mxfp8",
                {**shape, "mxfp8_out": True, "validation": VALIDATE},
                "gluon_dsv41_selected_attention_rope_mxfp8_gfx950",
            )  # fmt: skip
            cases.add(
                "attention", "dsv41_selected_attention", f"{label}-e4m3",
                {**shape, "validation": VALIDATE},
                "gluon_dsv41_selected_attention_rope_gfx950",
            )  # fmt: skip
    return cases


ROUTER_COMMON = {
    "model_profile": "dsv41_flash_tp4",
    "num_experts": 384,
    "topk": 6,
    "router_logits_dtype": "float32",
    "routed_scaling_factor": 1.5,
    "normalize_topk_weights": True,
}


def router(side: str) -> Cases:
    cases = Cases(f"dsv41_flash.dep8{side}", 10500, ROUTER_COMMON)
    main = side == "main"
    rows = [(m, None) for m in ROUTER_M] + [(m, "eager") for m in ROUTER_MIX_M]
    if not main:
        # dep8_router.json (reused) holds its rows; the served ones it lacks.
        rows = [(m, None) for m in DECODE_M] + [(MIX_M, "eager")]
    for m, timing in rows:
        suffix = "-eager" if timing else ""
        for gate in (False, True):
            parameters = {"tokens": m, "score_function": "sqrt_softplus"}
            if gate:
                parameters["gate"] = True
            if main:
                parameters["validation"] = VALIDATE
            cases.add(
                "moe", "topk",
                ("gate-topk" if gate else "topk") + f"-m{m}{suffix}",
                parameters, None, timing,
            )  # fmt: skip
    return cases


# ----------------------------------------------------------------- edges
# The served shapes the strict regions of the dispatch rework leave on main's
# path until timed (r3-rw-spec section 6, E1-E3). Each edge suite makes
# main's served call, checked against main's reference; main's side runs it
# with its area's MAIN_SWITCHES and the port's with its PORT_SWITCHES, so a
# case times both sides.
# E2: decode-only graphs of 16-32 requests (graph-row bins [16,32) and
# [32,48)) and 100-127 (the [96,112) and [112,128) bins, max 127), at the
# served table widths.
EDGE_DECODE_REQUESTS = (16, 24, 32, 100, 110, 127)
# E1: prefill windows (rows, cached prefixes): the short chunks (under 8,192
# tokens: 0.418 of computed tokens) at the chunk-start p10 (0) / p25 / p50 /
# p90 and at 8,192; full chunks before the region's first prefix (0, 8,192)
# and beyond its last (800,000: between the p99 597,760 and the max 950,272).
EDGE_PREFILL_WINDOWS = (
    (1024, (0, 8192, 24832, 67328, 238080)),
    (2048, (0, 8192, 24832, 67328, 238080)),
    (4096, (0, 8192, 24832, 67328, 238080)),
    (8192, (0, 8192, 800000)),
)
# E3: the GEMM buckets 257-384 (graphs of 48, 56 and 64 requests x 6) and
# 769-1,024 rows (the decode 1,024 bucket).
EDGE_DENSE_M = (288, 336, 384, 800, 960, 1024)


def served_contexts(rows: int) -> list[int]:
    """``rows`` per-row contexts of the served decode-step distribution: the
    SERVED_CONTEXTS list when it has one, else the weighted quantiles at
    (k + 0.5) / rows interpolated linearly in the quantile between the 278
    quantiles the SERVED_CONTEXTS lists hold (one distribution, so they are
    monotone together), clamped to the first and last outside them."""
    if rows in SERVED_CONTEXTS:
        return list(SERVED_CONTEXTS[rows])
    points = sorted(
        ((k + 0.5) / len(values), context)
        for values in SERVED_CONTEXTS.values()
        for k, context in enumerate(values)
    )
    out = []
    for k in range(rows):
        q = (k + 0.5) / rows
        if q <= points[0][0]:
            out.append(points[0][1])
            continue
        if q >= points[-1][0]:
            out.append(points[-1][1])
            continue
        hi = next(i for i, (pq, _) in enumerate(points) if pq >= q)
        (q0, c0), (q1, c1) = points[hi - 1], points[hi]
        out.append(round(c0 + (c1 - c0) * (q - q0) / (q1 - q0)) if q1 > q0 else c1)
    return out


def decode_indexer_edges() -> Cases:
    cases = Cases("dsv41_flash.dep8edge", 10700, DSV41_COMMON)
    for batch in EDGE_DECODE_REQUESTS:
        ctx = ",".join(str(c) for c in served_contexts(batch))
        for kind, ratio, selection, table_pages in _index_kinds():
            cases.add(
                "attention", "dsv41_index_topk",
                f"decode-{kind}-{ratio_name(ratio)}-b{batch}-t{Q_LEN}-served",
                {"batch": batch, "q_len_per_req": Q_LEN, "context_lengths": ctx,
                 "compress_ratio": ratio, "selection": selection,
                 "table_pages": table_pages, "query_chunk_size": 256,
                 "request_metadata": True, "validation": VALIDATE},
                "gluon_dsv41_index_topk_gfx950",
            )  # fmt: skip
    return cases


def prefill_indexer_edges() -> Cases:
    """The dense and source layers' windows only: the consumers' windows are
    main's path on the port at every shape (indexer_route.prefill_two_level)."""
    cases = Cases("dsv41_flash.dep8edge", 10800, DSV41_COMMON)
    for rows, starts in EDGE_PREFILL_WINDOWS:
        for start in starts:
            context = start + rows
            for kind, ratio, selection, _ in _index_kinds():
                if selection == "reindex":
                    continue
                cases.add(
                    "attention", "dsv41_index_topk",
                    f"prefill-{kind}-{ratio_name(ratio)}-c{rows}-s{start}",
                    {"batch": 1, "q_len_per_req": rows,
                     "context_lengths": str(context), "compress_ratio": ratio,
                     "selection": selection,
                     "table_pages": -(-(context // ratio) // 64),
                     "query_chunk_size": rows, "shared_table": True,
                     "validation": {"runs": 1, "query_rows": 64}},
                    "gluon_dsv41_index_topk_gfx950", "eager",
                )  # fmt: skip
    return cases


def dense_gemm_edges() -> Cases:
    cases = Cases("dsv41_flash.dep8edge", 10900)
    for name, n, k, _mix in PROJECTIONS:
        for m in EDGE_DENSE_M:
            cases.add(
                "gemm", "mm", f"{name}-m{m}-n{n}-k{k}-mxfp8",
                {"M": m, "N": n, "K": k, "quant": "mxfp8",
                 "block_size": [[1, 32]], "out_dtype": "bfloat16",
                 "validation": VALIDATE, "weight_preparation": "served"},
            )  # fmt: skip
    return cases


EDGE_AREAS = {
    "decode-indexer": decode_indexer_edges,
    "prefill-indexer": prefill_indexer_edges,
    "dense-gemm": dense_gemm_edges,
}

# N4b (dsv41-mi355-dep8-catch-up-vllm, r2-n4): the prefill windows the
# starting build's served prompt-carrying rounds (r2-trace) score on main's
# qtile path because PREFILL_INDEX_REGIONS has no row for them: windows of
# fewer than 1,024 rows at any history, and dense and source windows of
# 1,024-8,191 rows after more than 238,080 cached tokens (13.28 ms of qtile a
# prompt rank-step, 28.42 ms of the round's setter at 200-240k summed tokens;
# with the port's corners 99 % of it would take the two-level path or
# prefill32). Each window at cached prefixes across the served histories (the
# E1 edge timings end at 238,080 below 8,192 rows); main's call, timed with
# the prefill-indexer switch at 0 and 1 as the edge suites are.
N4B_PREFILL_WINDOWS = (
    (128, (16384, 65536, 262144, 524288, 800000)),
    (256, (16384, 65536, 262144, 524288, 800000)),
    (512, (16384, 65536, 262144, 524288, 800000)),
    (1024, (262144, 400000, 597760, 800000)),
    (2048, (262144, 400000, 597760, 800000)),
    (4096, (262144, 400000, 597760, 800000)),
    (6144, (262144, 400000, 597760, 800000)),
)


def prefill_indexer_n4b() -> Cases:
    """N4b's windows (``N4B_PREFILL_WINDOWS``), the dense and source layers'
    as ``prefill_indexer_edges`` makes them."""
    cases = Cases("dsv41_flash.dep8n4b", 11000, DSV41_COMMON)
    for rows, starts in N4B_PREFILL_WINDOWS:
        for start in starts:
            context = start + rows
            for kind, ratio, selection, _ in _index_kinds():
                if selection == "reindex":
                    continue
                cases.add(
                    "attention", "dsv41_index_topk",
                    f"prefill-{kind}-{ratio_name(ratio)}-c{rows}-s{start}",
                    {"batch": 1, "q_len_per_req": rows,
                     "context_lengths": str(context), "compress_ratio": ratio,
                     "selection": selection,
                     "table_pages": -(-(context // ratio) // 64),
                     "query_chunk_size": rows, "shared_table": True,
                     "validation": {"runs": 1, "query_rows": 64}},
                    "gluon_dsv41_index_topk_gfx950", "eager",
                )  # fmt: skip
    return cases


N4B_AREAS = {"prefill-indexer": prefill_indexer_n4b}

# The MXFP8 wo_a at prompt rows (candidate D1r, r2-d1r; WO_A_MXFP8_PROMPT_REGIONS,
# TOKENSPEED_DSV41_WO_A_MXFP8_PROMPT): the rows its GEMMs are timed at (a P3
# chunk and WO_A_MIX_M), and the candidate prompt tiles of the quantizing
# grouped GEMM swept at MIX_M beside its served prompt tile
# (decode._GROUPED_QUANT_PROMPT_CONFIGS): every tile that compiles for gfx950
# without a spill (compile_check.py, r2-d1r).
D1R_M = (8192,) + WO_A_MIX_M
D1R_PROMPT_TILES = (
    (128, 128, 128, 1, 4, 4, 1, 8),
    (128, 128, 128, 2, 2, 4, 1, 8),
    (64, 256, 256, 1, 4, 3, 1, 8),
    (128, 256, 128, 2, 2, 3, 1, 8),
    (256, 128, 128, 2, 2, 3, 1, 8),
    (128, 128, 256, 2, 2, 3, 1, 8),
    (64, 128, 256, 1, 4, 3, 1, 8),
    (128, 256, 256, 1, 4, 2, 1, 8),
)


def wo_a_prompt_d1r() -> Cases:
    """The MXFP8 wo_a at prompt rows against the served BF16 pair, eager (the
    prompt-carrying rounds run eagerly):

    - at each of ``D1R_M``: the served pair (main's BF16 grouped bmm,
      ``wo_a-g8-m{M}``, and wo_b's input quantize, ``wo_b_input-m{M}``), the
      quantizing grouped MXFP8 GEMM on the preshuffled copy
      (``wo_a-prompt-g8-m{M}``, its epilogue writes wo_b's input) and the
      large tile on the canonical copy then wo_b's quantize
      (``wo_a-large-g8-m{M}``);
    - at ``MIX_M``: ``D1R_PROMPT_TILES`` forced on the quantizing GEMM
      (``-t<tile>``);
    - at each ``PREFILL_WINDOWS`` window and layer kind: the served FP8
      prefill op with both RoPEs (``{window}-{kind}-op``, BF16 rows) and its
      group-32 epilogue (``-op-mxfp8``, the MXFP8 wo_a's input: their
      difference is the epilogue's cost), on one seed a pair. The MXFP8 form
      has no correctness reference here (its GPU tests check it bit for bit
      against quantize_fp8 of the BF16 rows)."""
    cases = Cases("dsv41_flash.dep8d1r", 11500)
    for m in D1R_M:
        cases.add(
            "gemm", "grouped_bf16_projection",
            f"wo_a-g8-m{m}-n1024-k4096-eager",
            {"groups": 8, "M": m, "N": 1024, "K": 4096,
             "x_token_stride": 32768, "dtype": "bfloat16",
             "form": "registered", "quantize_output": False,
             "validation": VALIDATE},
            None, "eager",
        )  # fmt: skip
        cases.add(
            "quantization", "fp8_with_scale", f"wo_b_input-m{m}-k8192-eager",
            {"M": m, "K": 8192, "granularity": "token_group", "group_size": 32,
             "scale_encoding": "ue8m0", "dtype": "bfloat16",
             "validation": VALIDATE},
            None, "eager",
        )  # fmt: skip
        for mode, name in (
            ("grouped_mxfp8_prompt_projection_fp8", "prompt"),
            ("grouped_mxfp8_projection_bf16", "large"),
        ):
            cases.add(
                "gemm", mode, f"wo_a-{name}-g8-m{m}-n1024-k4096-eager",
                {"groups": 8, "M": m, "N": 1024, "K": 4096,
                 "validation": VALIDATE},
                None, "eager",
            )  # fmt: skip
    for tile in D1R_PROMPT_TILES:
        bm, bn, bk, wm, wn, buffers = tile[:6]
        cases.add(
            "gemm", "grouped_mxfp8_prompt_projection_fp8",
            f"wo_a-prompt-g8-m{MIX_M}-n1024-k4096-t{bm}x{bn}x{bk}-w{wm}x{wn}"
            f"-b{buffers}-eager",
            {"groups": 8, "M": MIX_M, "N": 1024, "K": 4096,
             # One value: a list in a case's parameters is a sweep axis.
             "decode_config": [list(tile)], "validation": VALIDATE},
            None, "eager",
        )  # fmt: skip
    for window, requests in PREFILL_WINDOWS.items():
        for ratio in RATIOS:
            label = f"{window}-{ratio_name(ratio)}-op"
            seed = cases.seed + len(cases.cases)
            shape = {**DSV41_COMMON, "requests": requests, "compress_ratio": ratio,
                     "kv_dtype": "fp8", "selection": "shared", "qo_rope": "op"}  # fmt: skip
            cases.add(
                "attention", "dsv41_dense_prefill", label,
                {**shape, "validation": VALIDATE},
                "gluon_dsv41_selected_prefill_attention_rope_gfx950", "eager", seed,
            )  # fmt: skip
            cases.add(
                "attention", "dsv41_dense_prefill", f"{label}-mxfp8",
                {**shape, "out_group32": True},
                "gluon_dsv41_selected_prefill_attention_rope_mxfp8_gfx950", "eager",
                seed,
            )  # fmt: skip
    return cases


D1R_AREAS = {"wo-a-prompt": wo_a_prompt_d1r}
D1R_DESCRIPTION = (
    "DeepSeek V4.1 Flash DEP8 C=1024 {area}: the MXFP8 wo_a at prompt rows "
    "(candidate D1r, r2-d1r; WO_A_MXFP8_PROMPT_REGIONS, its switch "
    "TOKENSPEED_DSV41_WO_A_MXFP8_PROMPT) against the served BF16 pair, eager: "
    "the quantizing grouped MXFP8 GEMM (its prompt tile and the tile sweep) "
    "and the large tile with wo_b's quantize beside main's BF16 grouped bmm "
    "and wo_b's input quantize, and the FP8 prefill op's group-32 epilogue "
    "beside its BF16 rows at the prompt-carrying rank's windows. Written by "
    "dep8_served_cases.py."
)
N4B_DESCRIPTION = (
    "DeepSeek V4.1 Flash DEP8 C=1024 {area} at the windows the starting "
    "build's served prompt-carrying rounds score on main's qtile path outside "
    "PREFILL_INDEX_REGIONS (candidate N4b, r2-n4: fewer than 1,024 rows at "
    "any history; 1,024-8,191 rows after more than 238,080 cached tokens): "
    "main's served calls, each checked against main's reference; main's side "
    "times them with the area's forcing switch at 0 (dep8_served_cases.py "
    "--main-switches {area}), the port's with it at 1 (--port-switches "
    "{area}). Written by dep8_served_cases.py."
)
EDGE_DESCRIPTION = (
    "DeepSeek V4.1 Flash DEP8 C=1024 {area} at the served shapes the strict "
    "regions of the dispatch rework leave on main's path (r3-rw-spec section "
    "6, E1-E3): main's served calls, each checked against main's reference; "
    "main's side times them with the area's forcing switches at 0 "
    "(dep8_served_cases.py --main-switches {area}), the port's with them at "
    "1 (--port-switches {area}). Written by dep8_served_cases.py."
)


# The final suites for the ports onto main only (see the module docstring).
PORT_AREAS = ("decode-attention", "prefill-attention")
AREAS = {
    "decode-attention": (decode_attention, ()),
    "prefill-attention": (prefill_attention, ()),
    "decode-indexer": (decode_indexer, ()),
    "prefill-indexer": (prefill_indexer, ()),
    "dense-gemm": (dense_gemm, ("dep8_dense",)),
    "mhc": (mhc, ("dep8_mhc_seam",)),
    "wo-a": (wo_a, ()),
    "router": (router, ("dep8_router",)),
}
# Areas whose final suite times the port of the final build's version onto
# main (this branch) rather than the final build's registrations, with its
# own description.
PORT_DESCRIPTIONS = {
    "wo-a": (
        "DeepSeek V4.1 Flash DEP8 C=1024 wo-a at the served decode rows "
        "(r5-hours-h1) for the port of the DEP8 final build's T2 onto main: "
        "main's grouped MXFP8 quantizing GEMM at eight groups "
        "(gluon_grouped_mxfp8_projection_fp8_gfx950) and the served decode "
        "attention over E4M3 rows writing its input in the eight-wave "
        "kernel's epilogue (-mxfp8) beside the same call with its BF16 "
        "output (-e4m3: the epilogue's cost), each case checked against its "
        "reference; the model runs them inside WO_A_MXFP8_REGIONS "
        "(TOKENSPEED_DSV41_WO_A_MXFP8). The Mix rows keep main's BF16 path. "
        "Written by dep8_served_cases.py."
    ),
}
DESCRIPTIONS = {
    "main": (
        "DeepSeek V4.1 Flash DEP8 C=1024 {area} at the served shapes "
        "(r5-hours-h1), naming main's registrations and making main's served "
        "calls, each case checked against its reference where the generator "
        "has one. Written by dep8_served_cases.py."
    ),
    "final": (
        "DeepSeek V4.1 Flash DEP8 C=1024 {area} at the served shapes "
        "(r5-hours-h1) for the DEP8 final build's tree "
        "(5eb31db62738c0ecc9a75b2633cf76dcd1e5d755) and, later, for the "
        "ports of its kernels onto main: the final build's registrations, "
        "with only parameters its generators read{reuse}. Written by "
        "dep8_served_cases.py."
    ),
    "port": (
        "DeepSeek V4.1 Flash DEP8 C=1024 {area} at the served shapes "
        "(r5-hours-h1) for the DEP8 final build's kernels as ported onto "
        "main (the final build, 5eb31db62738c0ecc9a75b2633cf76dcd1e5d755, "
        "is not timed again): its registrations and switches, each case "
        "paired with its main twin by name and checked against its "
        "reference (the FP8 kernels held to their tests' bound). Written by "
        "dep8_served_cases.py."
    ),
    "port-indexer": (
        "DeepSeek V4.1 Flash DEP8 C=1024 {area} at the served shapes "
        "(r5-hours-h1) for the port of the DEP8 final build's "
        "(5eb31db62738c0ecc9a75b2633cf76dcd1e5d755) indexer onto main: the "
        "final build's registrations (walk32: the two-level path; the "
        "indexer's own: its routed call with the forcing switch "
        "TOKENSPEED_DSV41_DECODE_INDEX / TOKENSPEED_DSV41_PREFILL_INDEX=1 in "
        "the environment, main's path unset or =0), each case checked against "
        "main's reference and seeded as its main twin. Written by "
        "dep8_served_cases.py."
    ),
}


def outputs() -> dict[str, str]:
    """Every file this writes, by path relative to benchmarks/amd."""
    files = {}
    for area, (make, reused) in AREAS.items():
        key = area.replace("-", "_")
        for side in ("main", "final"):
            name = f"dep8_{side}_{key}"
            files[f"{CASE_DIR}/{name}.json"] = make(side).text()
            case_files = (name,) + (reused if side == "final" else ())
            reuse = (
                "; it reuses the final build's own " + ", ".join(reused)
                if side == "final" and reused
                else ""
            )
            if side == "final" and area in PORT_DESCRIPTIONS:
                description = PORT_DESCRIPTIONS[area]
            elif side == "final" and area in PORTED_AREAS:
                description = DESCRIPTIONS["port-indexer"]
            elif side == "final" and area in PORT_AREAS:
                description = DESCRIPTIONS["port"]
            else:
                description = DESCRIPTIONS[side]
            files[f"gfx950-dsv41-dep8-{side}-{area}.json"] = suite_text(
                area,
                side,
                description.format(area=area, reuse=reuse),
                case_files,
            )
    for area, make in EDGE_AREAS.items():
        name = f"dep8_edge_{area.replace('-', '_')}"
        files[f"{CASE_DIR}/{name}.json"] = make().text()
        files[f"gfx950-dsv41-dep8-edge-{area}.json"] = suite_text(
            area, "edge", EDGE_DESCRIPTION.format(area=area), (name,)
        )
    for area, make in N4B_AREAS.items():
        name = f"dep8_n4b_{area.replace('-', '_')}"
        files[f"{CASE_DIR}/{name}.json"] = make().text()
        files[f"gfx950-dsv41-dep8-n4b-{area}.json"] = suite_text(
            area, "n4b", N4B_DESCRIPTION.format(area=area), (name,)
        )
    for area, make in D1R_AREAS.items():
        name = f"dep8_d1r_{area.replace('-', '_')}"
        files[f"{CASE_DIR}/{name}.json"] = make().text()
        files[f"gfx950-dsv41-dep8-d1r-{area}.json"] = suite_text(
            area, "d1r", D1R_DESCRIPTION.format(area=area), (name,)
        )
    return files


def route_decisions() -> list[tuple[str, str]]:
    """``(case id, path)`` for each ported area's final case of
    ``gluon_dsv41_index_topk_gfx950`` with both indexer ports forced on
    (``indexer_route.PREFILL_FORCED`` / ``DECODE_FORCED`` True, restored
    after: what ``TOKENSPEED_DSV41_PREFILL_INDEX=1`` /
    ``TOKENSPEED_DSV41_DECODE_INDEX=1`` set at import, the routes the screens
    served everywhere with ``auto``): ``two-level`` when this
    tree's ``run_dsv41_csa2_index_topk`` route (``_two_level_route``, asked
    with meta tensors of the case's shapes: its page table, a 68-byte index
    cache, candidate blocks) takes the call; otherwise a prefill window's
    one-level scorer at the window's rows and keys (``prefill32`` or
    ``qtile``, ``indexer_route.prefill_scorer32``) and ``one-level`` for
    decode. A window the one-level path splits into tiles picks its scorer a
    tile at a time; at these windows every tile is at least 1,024 rows. The
    edge suites' indexer cases (``EDGE_AREAS``, main's call) and N4b's
    (``N4B_AREAS``) follow; a N4b window the one-level path tiles is named by
    its whole rows, as its first tile scores."""
    import torch
    from tokenspeed_kernel.ops.attention.dsv41._gluon import indexer as gi
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer_route

    saved = (indexer_route.PREFILL_FORCED, indexer_route.DECODE_FORCED)
    indexer_route.PREFILL_FORCED = indexer_route.DECODE_FORCED = True
    out = []
    try:
        for made in (
            decode_indexer("final"),
            prefill_indexer("final"),
            decode_indexer_edges(),
            prefill_indexer_edges(),
            prefill_indexer_n4b(),
        ):
            for case in made.cases:
                definition = case["definition"]
                if definition["registration"] != "gluon_dsv41_index_topk_gfx950":
                    continue
                p = definition["parameters"]
                shared = p.get("shared_table", False)
                rows = p["batch"] * p["q_len_per_req"]
                pages = p["table_pages"]
                meta = {"dtype": torch.int32, "device": "meta"}
                table = torch.empty((1 if shared else rows, pages), **meta)
                if shared:
                    table = table.expand(rows, -1)
                cache = torch.empty(
                    (pages + 1, 64, 68), dtype=torch.uint8, device="meta"
                )
                selection = p["selection"]
                blocks = (
                    torch.empty((rows, DSV41_COMMON["candidate_topk_blocks"]), **meta)
                    if selection == "reindex"
                    else None
                )
                topk_blocks = (
                    DSV41_COMMON["candidate_topk_blocks"]
                    if selection == "full_candidates"
                    else 0
                )
                two_level = gi._two_level_route(
                    table,
                    cache,
                    blocks,
                    DSV41_COMMON["index_topk"],
                    None,
                    gi.launch_gfx950_logits,
                    topk_blocks,
                )
                if two_level:
                    path = "two-level"
                elif shared and blocks is None:
                    scorer32 = indexer_route.prefill_scorer32(rows, pages * 64)
                    path = "prefill32" if scorer32 else "qtile"
                else:
                    path = "one-level"
                out.append((case["id"], path))
    finally:
        indexer_route.PREFILL_FORCED, indexer_route.DECODE_FORCED = saved
    return out


def case_ids(name: str) -> list[str]:
    """The case IDs of the case file ``CASE_DIR/<name>.json`` as written."""
    return [
        case["id"]
        for case in json.loads((AMD / CASE_DIR / f"{name}.json").read_text())["cases"]
    ]


def pairs(area: str) -> tuple[list[tuple[str, str]], list[str]]:
    """The main-* and final-* cases of ``area`` paired by shape: a main case's
    twin is the final case (its own file's, then the reused files') with the
    same name after the mode, else the final build's ``-served`` case of that
    name (the router GEMM's served selection in dep8_dense). Returns the pairs
    in main's order and the final cases no main case pairs with (the reused
    files' forced tiles and variants)."""
    key = area.replace("-", "_")
    final: dict[str, str] = {}
    for name in (f"dep8_final_{key}",) + AREAS[area][1]:
        for case_id in case_ids(name):
            final.setdefault(case_id.split("/", 1)[1], case_id)
    paired, used = [], set()
    for case_id in case_ids(f"dep8_main_{key}"):
        name = case_id.split("/", 1)[1]
        twin = final.get(name) or final.get(f"{name}-served")
        if twin is not None:
            paired.append((case_id, twin))
            used.add(twin)
    return paired, [case_id for case_id in final.values() if case_id not in used]


def parameter_names(text: str) -> set[str]:
    names = set()
    case_file = json.loads(text)
    names |= set(case_file.get("common_parameters", {}))
    for case in case_file["cases"]:
        names |= set(case["definition"]["parameters"])
    return names


def check_final_parameters(generators: Path) -> list[str]:
    """Parameters of the final suites' new cases that no file of the final
    build's generators quotes (``"name"``): each would be a parameter its
    generator does not read. The ``PORT_AREAS`` and ``PORT_DESCRIPTIONS``
    suites are for the ports only (the latter time main's kernels on this
    branch) and are not checked; the ``PORTED_AREAS``' ``PORT_PARAMETERS``
    are this branch's and are not checked either."""
    source = "\n".join(p.read_text() for p in sorted(generators.glob("*.py")))
    port_files = {
        f"/dep8_final_{area.replace('-', '_')}."
        for area in PORT_AREAS + tuple(PORT_DESCRIPTIONS)
    }
    missing = []
    ported = {f"/dep8_final_{area.replace('-', '_')}." for area in PORTED_AREAS}
    for path, text in outputs().items():
        if "/dep8_final_" not in path or any(name in path for name in port_files):
            continue
        port = any(key in path for key in ported)
        for name in sorted(parameter_names(text)):
            if port and name in PORT_PARAMETERS:
                continue
            if f'"{name}"' not in source:
                missing.append(f"{path}: {name}")
    return missing


def without_validation(text: str) -> str:
    """A case file's text with every case's ``validation`` parameter removed
    (a suite file, which holds no case, unchanged)."""
    data = json.loads(text)
    if "cases" not in data or not isinstance(data["cases"], list):
        return text
    for case in data["cases"]:
        case.get("definition", {}).get("parameters", {}).pop("validation", None)
    return json.dumps(data, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--prompt-chain",
        type=Path,
        metavar="CONFIG",
        help="with --out: paired prompt store EXPERIMENT",
    )
    parser.add_argument(
        "--decode-chain",
        type=Path,
        metavar="CONFIG",
        help="with --out: write only the paired decode experiment using the checkpoint config.json",
    )
    parser.add_argument(
        "--wo-b",
        action="store_true",
        help="with --decode-chain: EXPERIMENT on output B with the production grouped policy",
    )
    parser.add_argument(
        "--decode-coverage",
        action="store_true",
        help="with --decode-chain: only new checkpoint padding and eager peer cases",
    )
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    parser.add_argument(
        "--final-generators",
        type=Path,
        help="the final build's tokenspeed_kernel/benchmark/generators directory",
    )
    parser.add_argument(
        "--served-tolerance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="main's selected attention validated at SERVED_TOLERANCE "
        "(default); --no-served-tolerance: the generator's own bound",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="write the files under OUT (its benchmarks/amd layout) instead "
        "of this tree",
    )
    parser.add_argument(
        "--shapes",
        type=Path,
        help="with --out: the served shapes of FILE in place of this file's "
        "(SHAPES_RULE)",
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="with --out: every case without its validation (timing "
        "repetitions after a validated one)",
    )
    parser.add_argument(
        "--routes",
        action="store_true",
        help="print the indexer path each ported case's call takes under the routes",
    )
    parser.add_argument(
        "--pairs",
        choices=tuple(AREAS),
        help="print the area's main/final case-ID pairs, then its final-only cases",
    )
    parser.add_argument(
        "--port-switches",
        choices=tuple(PORT_SWITCHES),
        help="print the switches a port of the area's final kernels runs with",
    )
    parser.add_argument(
        "--main-switches",
        choices=tuple(MAIN_SWITCHES),
        help="print the area's forcing switches at 0 (main's path everywhere)",
    )
    args = parser.parse_args(argv)
    if args.routes:
        for case_id, path in route_decisions():
            print(f"{path:9} {case_id}")
        return 0
    if args.port_switches is not None:
        print(" ".join(PORT_SWITCHES[args.port_switches]))
        return 0
    if args.main_switches is not None:
        print(" ".join(MAIN_SWITCHES[args.main_switches]))
        return 0
    if args.pairs is not None:
        paired, alone = pairs(args.pairs)
        for main_id, final_id in paired:
            print(f"{main_id}\t{final_id}")
        for final_id in alone:
            print(f"final-only\t{final_id}")
        return 0
    if args.no_validation and args.out is None:
        parser.error("--no-validation writes only under --out")
    if args.shapes is not None:
        if args.out is None:
            parser.error("--shapes writes only under --out")
        try:
            apply_shapes(load_shapes(args.shapes))
        except (OSError, ValueError) as exc:
            parser.error(f"--shapes: {exc}")
    _SERVED["on"] = args.served_tolerance
    if args.final_generators is not None:
        missing = check_final_parameters(args.final_generators)
        for line in missing:
            print(f"not read by the final build's generators: {line}")
        print(f"final parameters checked: {len(missing)} not read")
        return 1 if missing else 0
    stale = []
    if args.prompt_chain and (
        args.decode_chain or args.no_validation or args.out is None
    ):
        parser.error("--prompt-chain requires --out, validation and no --decode-chain")
    if args.decode_chain and (args.out is None or args.no_validation):
        parser.error("--decode-chain requires --out and validation")
    if args.wo_b and (not args.decode_chain or args.decode_coverage):
        parser.error("--wo-b requires --decode-chain without --decode-coverage")
    if args.decode_coverage and not args.decode_chain:
        parser.error("--decode-coverage requires --decode-chain")
    files = (
        prompt_chain(args.prompt_chain)
        if args.prompt_chain
        else (
            decode_chain(
                args.decode_chain, coverage=args.decode_coverage, wo_b=args.wo_b
            )
            if args.decode_chain
            else outputs()
        )
    )
    for relative, text in files.items():
        if args.no_validation:
            text = without_validation(text)
        path = (args.out or AMD) / relative
        if args.out is not None and not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(relative)
        else:
            path.write_text(text)
    for relative in stale:
        print(f"differs from dep8_served_cases.py: {relative}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
