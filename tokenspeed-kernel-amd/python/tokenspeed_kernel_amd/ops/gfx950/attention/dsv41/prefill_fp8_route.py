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

"""Where the gfx950 FP8 prefill attention runs its overlapped prologue.

``launch_gluon_dsv41_dense_prefill_fp8_gfx950`` (``dense_prefill_fp8.py``)
compiles one of two prologue and epilogue forms around the same tile loop:

- ``main``: the served kernel. q's four 128-dim BF16 chunks load in a
  blocked layout, each element is divided by its head's E4M3 scale (an IEEE
  division: 132 of them a lane, about 1,300 VALU instructions), and the codes
  move into the QK MFMA's operand layout through LDS (ten barriers), all
  before tile 0's row ids load and its gather is issued; the output's inverse
  RoPE turns in the PV layout, its table held across the loop's last wait.
- ``PREFILL_FP8_OVERLAP``: tile 0's row ids load first and its gather is
  issued as soon as they land, behind q's loads (q in the operand layout
  itself: no LDS, no barrier) and before q is quantized, as vLLM's
  ``_sparse_mla_fp8`` does with its E4M3 q (aiter
  ``_gluon_kernels/gfx950/attention/sparse_mla_fp8.py``, ``Program.loop``);
  the per-head scale is applied as one reciprocal a head and a multiply with
  one FMA correction (Markstein's: the correctly rounded quotient, so the
  E4M3 codes are the division's); the output's inverse RoPE turns after the
  move into the store layout, as aiter's ``_epilogue_store`` does, its table
  loaded there. The same tile loop, softmax and stores: the output is bit for
  bit the served kernel's (the tests).

Both forms take the query RoPE (N4a's prologue), the output's inverse RoPE
and the group-32 MXFP8 store (D1r's ``out_group32``), in every combination.

``PREFILL_FP8_OVERLAP_REGIONS`` is keyed by the call: platform, model,
``kvp1/<kind>`` (the FP8 prefill runs only at KV parallelism 1; ``kind`` is
``swa`` for a window-only call, ``SWA_WIDTH`` keys or fewer a row, else
``csa`` for the compressed layers' window plus top-k selection), the query
heads and the rows the call launches. It has no row until a single-GPU
screen times the overlapped form faster at the served shapes, so ``main``
runs everywhere by default. Its forcing switch
``TOKENSPEED_DSV41_PREFILL_FP8_OVERLAP`` (read once, at import): unset, the
table decides; ``1``, the overlapped form at every call; ``0``, ``main``'s at
every call. Pure Python: no GPU needed to ask.
"""

from __future__ import annotations

from tokenspeed_kernel.regions import (
    MAIN,
    RegionKey,
    RegionRow,
    RegionTable,
    Span,
    read_force_switch,
)

__all__ = [
    "CSA",
    "PREFILL_FP8_OVERLAP",
    "PREFILL_FP8_OVERLAP_REGIONS",
    "PREFILL_FP8_OVERLAP_SWITCH",
    "SWA",
    "SWA_WIDTH",
    "prefill_fp8_overlap",
    "prefill_fp8_overlap_key",
]

PREFILL_FP8_OVERLAP = "q_overlap"
PREFILL_FP8_OVERLAP_SWITCH = "TOKENSPEED_DSV41_PREFILL_FP8_OVERLAP"
_PLATFORM = "gfx950"
_MODEL = "deepseek_v41"
# Layer kinds as the key's layout names them: the sliding-window layers'
# window-only rows, and the compressed layers' window plus top-k rows.
SWA = "swa"
CSA = "csa"
# The sliding window's keys a row (DeepSeek V4.1's swa_window): a call whose
# rows hold no more is a window-only (SWA) layer's.
SWA_WIDTH = 128

# The rows a single-GPU screen times the overlapped prologue faster than the
# served one at, by layer kind: r3-scr6's window (inputs/r3-p1/areas.json, one
# GPU, TokenSpeed 1b048dd2) timed every P1-P3 case lower in both stores, 64
# heads, at 8,192 (P3) and 32,400 (P1, P2) rows a call; r3-scr7's band screen
# (inputs/r3-scr7/areas.json, one GPU, TokenSpeed 5d27de8b) timed every case
# lower in both stores at 32,401, 32,584 and 32,768 rows a call (the busiest
# rank's four chunks with the last 7,825 / 8,008 / 8,192 tokens), so each
# kind's row is 64 heads at 8,192-32,768 rows (the step budget; the counts
# between the timed ones were not timed); main runs everywhere else.
_OVERLAP_EVIDENCE = (
    "dsv41-mi355-dep8-catch-up-vllm r3-scr6 p1-prefill-attention window and "
    "r3-scr7 band screen (ts-p1 / ts-served, range_compare.py ratio of medians "
    "[bounds], BF16 store; group-32 store alike)"
)
# (layer kind, the verdicts at 32,400 and 8,192 rows (r3-scr6) and at 32,768,
# 32,401 and 32,584 rows (r3-scr7))
_OVERLAP_ROWS: tuple[tuple[str, str], ...] = (
    (
        SWA,
        "p1-swa 0.726 [0.725, 0.727], p2-swa 0.724 [0.721, 0.727], p3-swa "
        "0.769 [0.768, 0.771]; r3-scr7 32,768 0.730 [0.727, 0.735], 32,401 "
        "0.728 [0.725, 0.736], 32,584 0.729 [0.725, 0.731]; all lower",
    ),
    (
        CSA,
        "p1-csa1 0.872 [0.858, 0.886], p1-csa2 0.877 [0.872, 0.881], p2-csa1 "
        "0.865 [0.864, 0.866], p2-csa2 0.860 [0.858, 0.863], p3-csa1 0.860 "
        "[0.859, 0.860], p3-csa2 0.859 [0.859, 0.860]; r3-scr7 csa1 / csa2 "
        "32,768 0.881 [0.878, 0.896] / 0.891 [0.872, 0.897], 32,401 0.888 "
        "[0.869, 0.898] / 0.887 [0.876, 0.898], 32,584 0.883 [0.856, 0.905] / "
        "0.883 [0.850, 0.901]; all lower",
    ),
)
PREFILL_FP8_OVERLAP_REGIONS = RegionTable(
    name="dsv41-prefill-fp8-overlap",
    switch=PREFILL_FP8_OVERLAP_SWITCH,
    rows=tuple(
        RegionRow(
            PREFILL_FP8_OVERLAP,
            platform=_PLATFORM,
            model=_MODEL,
            layout=f"kvp1/{kind}",
            heads=Span(64, 64),
            rows=Span(8192, 32768),
            evidence=f"{_OVERLAP_EVIDENCE}: {verdicts}",
        )
        for kind, verdicts in _OVERLAP_ROWS
    ),
    forced_impl=PREFILL_FP8_OVERLAP,
)

# The switch as read once, at import (a launch reads no environment).
_FORCED = read_force_switch(PREFILL_FP8_OVERLAP_SWITCH)
# ``prefill_fp8_overlap``'s default: the switch as read at import.
_SWITCH = object()


def prefill_fp8_overlap_key(heads: int, rows: int, width: int) -> RegionKey:
    """``PREFILL_FP8_OVERLAP_REGIONS``' key for one FP8 prefill call of
    ``rows`` query rows, ``heads`` heads and ``width`` selected keys a row."""
    kind = SWA if width <= SWA_WIDTH else CSA
    return RegionKey(
        platform=_PLATFORM,
        model=_MODEL,
        layout=f"kvp1/{kind}",
        heads=heads,
        rows=rows,
    )


def prefill_fp8_overlap(
    heads: int, rows: int, width: int, forced: bool | None | object = _SWITCH
) -> bool:
    """Whether the call runs the overlapped prologue: the table at its key
    under ``forced`` (``read_force_switch``'s value; default the switch as
    read at import)."""
    if forced is _SWITCH:
        forced = _FORCED
    key = prefill_fp8_overlap_key(heads, rows, width)
    impl = PREFILL_FP8_OVERLAP_REGIONS.resolve(key, forced)
    assert impl in (MAIN, PREFILL_FP8_OVERLAP), impl
    return impl == PREFILL_FP8_OVERLAP
