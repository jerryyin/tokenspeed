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

"""Where DeepSeek V4.1's FP8 attention runs by default (a region table).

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
"""

from __future__ import annotations

from tokenspeed_kernel.regions import MAIN, RegionKey, RegionRow, RegionTable, Span

__all__ = [
    "FP8_ATTENTION",
    "FP8_ATTENTION_REGIONS",
    "FP8_ATTENTION_SWITCH",
    "MAIN",
    "fp8_attention_key",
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
