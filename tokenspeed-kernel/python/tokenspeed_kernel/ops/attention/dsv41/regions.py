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

"""Where DeepSeek V4.1's FP8 attention and its MXFP8 wo_a run by default
(the region tables below).

FP8 attention is E4M3 KV rows at unit scale (``v41_e4m3``: the SWA and
global rows as 512 E4M3 codes, vLLM's per-tensor FP8 rows), the gfx950
eight-wave decode attention reading them in place with FP8 operands, and the
FP8-dot prefill over an E4M3 copy of the prefill workspace, both with the
query's RoPE (and the prefill output's inverse RoPE) inside the kernel.
``main`` stores the checkpoint's V4.1 rows and attends in BF16.

It is a broad default: on wherever its kernels run (gfx950, KV parallelism
1, at least 64 query heads a rank), not only at the shapes it was measured
at; each kernel keeps its own predicate inside that row (the decode kernel
whole 64-head blocks and at most 256 SWA / 1,024 global slots a row,
otherwise the portable gather and dense attention over the same rows; the
FP8 prefill 64 or 128 heads, otherwise the BF16 workspace). It was measured
only at DeepSeek V4.1 Flash DEP8 C=1024 (attention TP 1, 64 heads a rank),
the row's ``evidence``.

The table's one forcing switch is ``TOKENSPEED_DSV41_KV_E4M3``, read once at
server start (the rows size the KV pool): unset, the table decides; ``1``,
FP8 attention wherever its kernels can serve (refused at start elsewhere:
another target, KV parallelism); ``0``, ``main``'s V4.1 rows and BF16
attention everywhere.

``WO_A_MXFP8_REGIONS`` says at which decode rows the attention output's
projection runs as vLLM's ROCm model runs it at attention TP 1 (eight wo_a
groups a rank): the decode attention writes wo_a's input as group-32 MXFP8
in its epilogue (the gfx950 eight-wave kernel over E4M3 rows, where a row
runs in one split) and one grouped MXFP8 GEMM, whose epilogue writes wo_b's
group-32 input, takes it (``grouped_mxfp8_projection_quantize_fp8`` on the
E4M3 copy of wo_a). ``main`` at eight groups keeps the BF16 bmm and wo_b's
quantize; at TP4's two groups ``main`` already runs the MXFP8 path, which
the table does not key. The key's ``rows`` are the launched (graph-padded)
decode rows. Its forcing switch ``TOKENSPEED_DSV41_WO_A_MXFP8`` is read
once where a layer is built: unset, the table decides; ``1``, wherever the
kernels serve the rows (the attention falls back to its BF16 output, and
wo_a to main's BF16 path, at rows its epilogue cannot write: split rows);
``0``, main everywhere (no E4M3 copy of wo_a is made then, nor where no row
of the table can run).

``WO_A_MXFP8_PROMPT_REGIONS`` is the same pair at prompt rows (pure prefill
and mixed rounds, where the query's RoPE is deferred into the attention): the
FP8 prefill attention over the E4M3 workspace writes wo_a's group-32 MXFP8
input in its epilogue, a mixed round's decode rows through the eight-wave
kernel's epilogue. Two GEMMs can then take it, a row naming which: the
grouped MXFP8 decode kernel with its MXFP8 epilogue at the call's rows on the
same E4M3 copy of wo_a (``WO_A_MXFP8_PROMPT``: its preshuffled weight, as
vLLM's AITER ``batched_gemm_a8w8_mxscale_bpreshuffle`` reads its weight above
1,024 rows, and no quantize for wo_b), or the 256 x 256 large tile with the
group offset (``WO_A_MXFP8_PROMPT_LARGE``: a canonical E4M3 copy of wo_a, 32
MiB a layer more, made only where a row names it; BF16 out, then wo_b's own
quantize as the served path runs it). Its forcing switch ``TOKENSPEED_DSV41_WO_A_MXFP8_PROMPT`` is
read once where a layer is built: unset, the table decides; ``1``, wherever
the kernels serve the call with ``WO_A_MXFP8_PROMPT`` outside the rows (a
mixed round whose decode rows run split keeps main's BF16 path, decided
before any launch); ``0``, main at prompt rows.
It is its own switch, not ``TOKENSPEED_DSV41_WO_A_MXFP8``'s, so the decode
rows' served region and the prompt rows' change are forced apart for tests
and A/B (an hour judging this one keeps the decode rows as served).
"""

from __future__ import annotations

from dataclasses import replace

from tokenspeed_kernel.regions import MAIN, RegionKey, RegionRow, RegionTable, Span

__all__ = [
    "FP8_ATTENTION",
    "FP8_ATTENTION_REGIONS",
    "FP8_ATTENTION_SWITCH",
    "MAIN",
    "MIXED_QUERY_ROPE",
    "MIXED_QUERY_ROPE_REGIONS",
    "MIXED_QUERY_ROPE_SWITCH",
    "WO_A_MXFP8",
    "WO_A_MXFP8_GROUPS",
    "WO_A_MXFP8_PROMPT",
    "WO_A_MXFP8_PROMPT_LARGE",
    "WO_A_MXFP8_PROMPT_REGIONS",
    "WO_A_MXFP8_PROMPT_SWITCH",
    "WO_A_MXFP8_REGIONS",
    "WO_A_MXFP8_SWITCH",
    "fp8_attention_key",
    "mixed_query_rope_key",
    "wo_a_mxfp8_key",
    "wo_a_mxfp8_may_run",
    "wo_a_mxfp8_prompt_key",
    "wo_a_mxfp8_prompt_large_may_run",
    "wo_a_mxfp8_prompt_may_run",
]

# The implementation the rows name: E4M3 KV rows, FP8 decode and prefill.
FP8_ATTENTION = "fp8_e4m3"
FP8_ATTENTION_SWITCH = "TOKENSPEED_DSV41_KV_E4M3"
MODEL = "deepseek_v41"

FP8_ATTENTION_REGIONS = RegionTable(
    name="dsv41-fp8-attention",
    switch=FP8_ATTENTION_SWITCH,
    rows=(
        RegionRow(
            FP8_ATTENTION,
            "gfx950",
            MODEL,
            "kvp1",
            heads=Span(64),
            evidence=(
                "broad default (the user's ruling of 2026-12-25: attention "
                "moving from BF16 to FP8), measured only at DEP8 C=1024, "
                "attention TP 1, 64 heads a rank. r2-kref attention-only "
                "spans, main -> FP8 over E4M3 rows: decode steps of 2 "
                "window-only + 18 ratio-2 + 20 ratio-1 calls at p10 276 live "
                "/ 426 launched rows 0.381 [0.378, 0.387], p50 444 / 492 "
                "0.399 [0.393, 0.404], p90 516 / 570 0.370 [0.364, 0.374], "
                "Mix 72 rows eager 0.487; prefill (40 calls a step, 8,192-"
                "token chunks) P1 after 24,832-238,080 cached 0.394 [0.388, "
                "0.406], P2 0.392, P3 after 597,760 0.398. Screen att-b "
                "x1.11734 against ref-a (r2c-screens-s1); GSM8K gatt 1,170 / "
                "1,178 of 1,319 against g's 1,174 / 1,176."
            ),
        ),
    ),
)


def fp8_attention_key(platform: str, kvp_size: int, heads: int) -> RegionKey:
    """The table's key for a DeepSeek V4.1 server: its platform tag
    (``tokenspeed_kernel.regions.platform_tag``), its KV-parallel size and
    the query heads one rank attends (``num_attention_heads`` over the
    attention TP size)."""
    return RegionKey(
        platform=platform, model=MODEL, layout=f"kvp{kvp_size}", heads=heads
    )


# The implementation WO_A_MXFP8_REGIONS names: the attention's group-32 MXFP8
# epilogue feeding the grouped MXFP8 wo_a with its MXFP8 epilogue for wo_b.
WO_A_MXFP8 = "mxfp8_wo_a"
WO_A_MXFP8_SWITCH = "TOKENSPEED_DSV41_WO_A_MXFP8"
# The wo_a groups a rank the table keys: attention TP 1's eight (64 heads a
# rank). Other group counts keep main's own choice (TP4's two run main's
# grouped MXFP8 GEMM already), whatever the table says.
WO_A_MXFP8_GROUPS = 8

# The rows a single-GPU window timed the pair (attention with the group-32
# epilogue + grouped MXFP8 wo_a) faster than the served pair (attention BF16
# rows + BF16 bmm + wo_b's quantize) at a launched row count, bridged only
# between faster timed rows; main everywhere else.
WO_A_MXFP8_REGIONS = RegionTable(
    name="dsv41-wo-a-mxfp8",
    switch=WO_A_MXFP8_SWITCH,
    rows=(
        RegionRow(
            WO_A_MXFP8,
            "gfx950",
            MODEL,
            "kvp1",
            heads=Span(64, 64),
            rows=Span(150, 636),
            evidence=(
                "r2-scr (dsv41-mi355-dep8-catch-up-vllm round 2) single-GPU "
                "window w2-woa (inputs/r2-woa/areas.json) at H1's served "
                "shapes, 5 repetitions round-robin, every window admissible: "
                "new (eight-group grouped MXFP8 wo_a + the attention epilogue's "
                "cost) / served (BF16 bmm + wo_b's quantize), medians "
                "[conservative bounds], every timed row lower: 150 0.668 "
                "[0.649, 0.702], 180 0.508, 210 0.497, 240 0.488, 288 0.639, "
                "426 0.569, 468 0.677, 486 0.674, 510 0.666, 522 0.761, 558 "
                "0.761 [0.730, 0.833], 594 0.749, 636 0.720 [0.693, 0.773] "
                "(rows between them bridged; 129-149 untimed and 637 up "
                "untimed stay main's); D1n -0.8478 [-0.9325, -0.6832] ms a "
                "decode-only round"
            ),
        ),
    ),
    forced_impl=WO_A_MXFP8,
)


def wo_a_mxfp8_key(platform: str, kvp_size: int, heads: int, rows: int) -> RegionKey:
    """``WO_A_MXFP8_REGIONS``' key for one decode call: the platform tag
    (``tokenspeed_kernel.regions.platform_tag``), the KV-parallel size, the
    query heads one rank attends and the call's launched rows."""
    return RegionKey(
        platform=platform, model=MODEL, layout=f"kvp{kvp_size}", heads=heads, rows=rows
    )


def wo_a_mxfp8_may_run(
    platform: str, kvp_size: int, heads: int, forced: bool | None
) -> bool:
    """Whether ``WO_A_MXFP8_REGIONS`` can run the MXFP8 wo_a at some row count
    of a layer with this key (rows aside) under ``forced`` (the switch as
    read once by ``WO_A_MXFP8_REGIONS.forced``): the layer then keeps an E4M3
    copy of its wo_a."""
    if forced is not None:
        return forced
    key = wo_a_mxfp8_key(platform, kvp_size, heads, 0)
    return any(
        row.impl == WO_A_MXFP8 and row.covers(replace(key, rows=row.rows.lo))
        for row in WO_A_MXFP8_REGIONS.rows
    )


# A mixed round's query RoPE in the attention (candidate N4a of
# dsv41-mi355-dep8-catch-up-vllm, request r2-n4). In a pure prefill round the
# layer hands the attention its query before the RoPE and the FP8 prefill
# kernel rotates it in its prologue and the output back in its epilogue. A
# mixed round (prompt rows and decode rows in one forward, every
# prompt-carrying round at DEP8 C=1024) instead rotates all its query rows in
# place before the attention and the prompt rows' output after it: two eager
# rope_inplace passes over [rows, 64 heads, 512] a layer, 14.0 ms of the
# round's setter in r2-trace's prompt-carrying rounds of 200-240k summed prompt
# tokens. ``MIXED_QUERY_ROPE`` hands a mixed round's query unrotated to both
# halves (forward_v41's extend and decode children), as the old final build
# (f1061d25, TOKENSPEED_DSV41_FUSED_ATTN_ROPE) did: the prefill rows are
# rotated inside the FP8 prefill kernel, the decode rows inside the decode
# attention, bit-identical to the separate launches. The key is the mixed
# call's: platform, model, ``kvp<N>``, query heads a rank and the rows the
# call launches. Its rows are where a single-GPU screen timed the mixed call
# fused faster than separate at the served shapes (r2-scr); unset, main's
# separate launches run everywhere else; its forcing switch
# TOKENSPEED_DSV41_MIXED_QUERY_ROPE (read once, at backend start): ``1``
# fuses wherever the backend serves it (KV parallelism 1, no operator query
# group), ``0`` main's everywhere.
MIXED_QUERY_ROPE = "fused"
MIXED_QUERY_ROPE_SWITCH = "TOKENSPEED_DSV41_MIXED_QUERY_ROPE"

MIXED_QUERY_ROPE_REGIONS = RegionTable(
    name="dsv41-mixed-query-rope",
    switch=MIXED_QUERY_ROPE_SWITCH,
    rows=(
        RegionRow(
            MIXED_QUERY_ROPE,
            "gfx950",
            MODEL,
            "kvp1",
            heads=Span(64, 64),
            rows=Span(8192, 32768),
            evidence=(
                "r2-scr (dsv41-mi355-dep8-catch-up-vllm round 2) single-GPU "
                "area n4a-mixed-prefill-attention (inputs/r2-n4/areas.json), "
                "5 repetitions round-robin, every window admissible: the FP8 "
                "prefill call with the query and output RoPE fused against "
                "the Mix pass's separate launches (-pr5091, op_mixed), fused / "
                "separate of the medians [conservative bounds], every case "
                "lower: P1 (32,400 rows after 24,832-238,080 cached) "
                "window-only 0.806 [0.798, 0.816], ratio-1 0.887 [0.865, "
                "0.904], ratio-2 0.890 [0.884, 0.947]; P2 (32,400 rows, six "
                "requests to 597,760 cached) 0.804 / 0.888 / 0.900; P3 (8,192 "
                "rows after 597,760) 0.791 / 0.885 / 0.885; 40 layers (2 + 20 + "
                "18) at P1: separate - fused 13.38 ms a prompt-carrying round. "
                "Rows 8,192-32,400 timed, 32,401-32,768 (the 32,768-token "
                "chunk's cap) the same per-row work; below 8,192 untimed, "
                "main's"
            ),
        ),
    ),
    forced_impl=MIXED_QUERY_ROPE,
)


def mixed_query_rope_key(
    platform: str, kvp_size: int, heads: int, rows: int
) -> RegionKey:
    """``MIXED_QUERY_ROPE_REGIONS``' key for one mixed attention call: the
    platform tag, KV-parallel size, query heads a rank and the rows (prompt
    and decode) the call launches."""
    return RegionKey(
        platform=platform,
        model=MODEL,
        layout=f"kvp{kvp_size}",
        heads=heads,
        rows=rows,
    )


# woa's phase 2 (candidate D1r of dsv41-mi355-dep8-catch-up-vllm, request
# r2-d1r): the MXFP8 wo_a at prompt rows. At 32,768 rows TokenSpeed's served
# wo_a (BF16 grouped bmm + wo_b's input quantize) took 1,771.83 us a layer
# against vLLM's 1,033.57 (r2-kwin, P2-woa: 29.57 ms a prompt-carrying round
# over 40 layers). The attention's epilogue writes wo_a's input, so no
# quantize launch follows the attention at any row (the reason the rebuild's
# FP8 wo_a port lost, removed as at decode rows).
WO_A_MXFP8_PROMPT = "mxfp8_wo_a_prompt"
# The same attention epilogue feeding the large-tile grouped GEMM on a
# canonical E4M3 copy of wo_a (BF16 out, then wo_b's quantize): the design of
# r2-woa's phase 2 as written, timed beside WO_A_MXFP8_PROMPT by the screen.
WO_A_MXFP8_PROMPT_LARGE = "mxfp8_wo_a_prompt_large_tile"
WO_A_MXFP8_PROMPT_SWITCH = "TOKENSPEED_DSV41_WO_A_MXFP8_PROMPT"

# The rows (the attention call's: a pure prefill's prompt rows, or a mixed
# round's prompt and decode rows) a single-GPU window times the pair (the
# prefill attention with the group-32 epilogue + the grouped MXFP8 GEMM)
# faster than the served pair (the attention's BF16 rows + BF16 bmm + wo_b's
# quantize); main runs everywhere else by default.
WO_A_MXFP8_PROMPT_REGIONS = RegionTable(
    name="dsv41-wo-a-mxfp8-prompt",
    switch=WO_A_MXFP8_PROMPT_SWITCH,
    rows=(
        RegionRow(
            WO_A_MXFP8_PROMPT_LARGE,
            "gfx950",
            MODEL,
            "kvp1",
            heads=Span(64, 64),
            rows=Span(8192, 32768),
            evidence=(
                "r3-d1r (dsv41-mi355-dep8-catch-up-vllm round 3) single-GPU "
                "area d2-woa-prompt (inputs/r2-d1r/areas.json), 5 repetitions "
                "round-robin, every window admissible: the large pair (the "
                "large-tile grouped GEMM on the canonical E4M3 copy + wo_b's "
                "quantize + the prefill epilogue's cost) against the served "
                "pair (BF16 grouped bmm + wo_b's quantize), large / served of "
                "the medians [conservative bounds], every timed row lower: "
                "8,192 rows 0.843 [0.798, 0.864], 22,408 0.734 [0.708, "
                "0.750], 31,083 0.723 [0.697, 0.735], 32,768 0.767 [0.748, "
                "0.778]; 40 layers at 32,768 rows: -16.37 ms a "
                "prompt-carrying round [-17.22, -15.76]. Rows 8,192-32,768 "
                "(N4a's MIXED_QUERY_ROPE_REGIONS rows, the deferred query "
                "RoPE the prompt rows' MXFP8 input needs); the large tile's "
                "BF16 output within the derived accumulation and rounding "
                "bound against FP32 and FP64 references and beside the "
                "served BF16 path (r3-scr4, test_grouped_mxfp8_wo_a_prompt)"
            ),
        ),
    ),
    forced_impl=WO_A_MXFP8_PROMPT,
)


def wo_a_mxfp8_prompt_key(
    platform: str, kvp_size: int, heads: int, rows: int
) -> RegionKey:
    """``WO_A_MXFP8_PROMPT_REGIONS``' key for one prefill or mixed attention
    call: the platform tag, the KV-parallel size, the query heads one rank
    attends and the rows the call launches (prompt and decode rows of a
    mixed round)."""
    return RegionKey(
        platform=platform, model=MODEL, layout=f"kvp{kvp_size}", heads=heads, rows=rows
    )


def wo_a_mxfp8_prompt_may_run(
    platform: str, kvp_size: int, heads: int, forced: bool | None
) -> bool:
    """Whether ``WO_A_MXFP8_PROMPT_REGIONS`` can run the MXFP8 wo_a at some
    prompt row count of a layer with this key under ``forced`` (its switch as
    read once): the layer then keeps the E4M3 copy of its wo_a."""
    if forced is not None:
        return forced
    key = wo_a_mxfp8_prompt_key(platform, kvp_size, heads, 0)
    return any(
        row.impl in (WO_A_MXFP8_PROMPT, WO_A_MXFP8_PROMPT_LARGE)
        and row.covers(replace(key, rows=row.rows.lo))
        for row in WO_A_MXFP8_PROMPT_REGIONS.rows
    )


def wo_a_mxfp8_prompt_large_may_run(
    platform: str, kvp_size: int, heads: int, forced: bool | None
) -> bool:
    """Whether a ``WO_A_MXFP8_PROMPT_REGIONS`` row of this layer's key names
    the large tile (``WO_A_MXFP8_PROMPT_LARGE``) under ``forced``: the layer
    then also keeps the canonical E4M3 copy of its wo_a. The switch's ``1``
    forces ``WO_A_MXFP8_PROMPT`` outside the rows, so only a row makes it."""
    if forced is False:
        return False
    key = wo_a_mxfp8_prompt_key(platform, kvp_size, heads, 0)
    return any(
        row.impl == WO_A_MXFP8_PROMPT_LARGE
        and row.covers(replace(key, rows=row.rows.lo))
        for row in WO_A_MXFP8_PROMPT_REGIONS.rows
    )
