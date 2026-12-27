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

"""Persistent output rows for Gluon Petit's captured decode calls.

A captured Petit call of ``num_tokens`` rows writes only its first
``num_tokens * live // padded`` rows (its Combine skips a padded replay's
filler rows), so ``gluon_petit_mxfp4_megamoe_apply`` zeroes the rest of each
call's freshly allocated output with ``_zero_padded_moe_rows_kernel`` before
Petit's launches (``_zero_filler_rows``): one more launch a MoE layer, on the
routed path just before ``MegaMoEStage12``. At DEP8 C=1024 decode it takes
6.8 us of the 336 us layer (40 launches a decode-only round, 0.27 ms;
r2-trace's kept trace, ``kernel_components.py --launch-timeline``).

``persistent_output`` gives each workspace one zero-initialised
``[PERSISTENT_OUTPUT_MAX_ROWS, model_dim]`` buffer, allocated when the
workspace is built (outside any capture), and a selected call writes its
output into the buffer's first ``num_tokens`` rows instead and launches no
zeroing kernel. Only Petit's Combine ever writes the buffer, and only live
rows, so a filler row holds zeros or the finite combined row an earlier call
left there, never the uninitialised graph-pool memory the zeroing exists to
keep out of the filler rows (a non-finite row became an out-of-range expert
id). Live rows are Combine's output bit for bit either way. A layer's output
is read (the routed + shared sum, the HC post) before the next layer's Combine
writes the buffer again, and a workspace runs one call at a time, as its
symmetric heap already requires.

The region table is empty: the change is off by default and forced on by
``TOKENSPEED_PETIT_PERSISTENT_OUTPUT=1`` (read once at import; "0" or unset:
the zeroing launch everywhere). It can run only where the zeroing launch runs
and the buffer holds the rows: captured, finalized calls of 1 to
``PERSISTENT_OUTPUT_MAX_ROWS`` rows of DeepSeek V4.1 Flash's Petit geometries
(``PERSISTENT_OUTPUT_GEOMETRIES``). ``PROPOSED_REGION`` is the region a screen
would admit into the table: EP8 and the decode modes' 1-1,024 rows
(``PETIT_DECODE_REGIONS``), the rows the DEP8 C=1024 decode graphs replay.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.regions import (
    MAIN,
    RegionKey,
    RegionRow,
    RegionTable,
    Span,
)

PERSISTENT_OUTPUT = "persistent_output"
# The buffer's rows: the decode modes' largest call (PETIT_DECODE_REGIONS).
PERSISTENT_OUTPUT_MAX_ROWS = 1024
# (slots, top-k, hidden, padded intermediate) of DeepSeek V4.1 Flash's Petit
# calls: the target, its 32-replica placement, the DSpark draft.
PERSISTENT_OUTPUT_GEOMETRIES = (
    (384, 6, 5120, 2560),
    (416, 6, 5120, 2560),
    (128, 3, 5120, 2560),
)
_EVIDENCE = (
    "proposed (dsv41-mi355-dep8-catch-up-vllm r2-n2): r2-trace's decode-only "
    "round, _zero_padded_moe_rows_kernel 6.8 us a layer before MegaMoEStage12; "
    "not yet screened"
)
PROPOSED_REGION = tuple(
    RegionRow(
        impl=PERSISTENT_OUTPUT,
        platform="gfx950",
        model="*",
        layout="ep8",
        rows=Span(1, PERSISTENT_OUTPUT_MAX_ROWS),
        shape=geometry,
        evidence=_EVIDENCE,
    )
    for geometry in PERSISTENT_OUTPUT_GEOMETRIES
)
PETIT_PERSISTENT_OUTPUT_REGIONS = RegionTable(
    name="petit_persistent_output",
    switch="TOKENSPEED_PETIT_PERSISTENT_OUTPUT",
    rows=(),
    forced_impl=PERSISTENT_OUTPUT,
)
kPersistentOutputForced = PETIT_PERSISTENT_OUTPUT_REGIONS.forced()
# A ``forced`` argument left at this reads kPersistentOutputForced when called.
_SWITCH = object()


def region_key(world_size: int, num_tokens: int, geometry) -> RegionKey:
    """The table's key of one rank's call: Petit launches on gfx950 only."""
    return RegionKey(
        platform="gfx950",
        model="any",
        layout=f"ep{int(world_size)}",
        rows=int(num_tokens),
        shape=tuple(int(x) for x in geometry),
    )


def can_run(geometry) -> bool:
    """Whether a workspace of this geometry may take persistent output rows."""
    return tuple(int(x) for x in geometry) in PERSISTENT_OUTPUT_GEOMETRIES


def workspace_takes_rows(
    world_size: int, geometry, forced=_SWITCH, table: RegionTable | None = None
) -> bool:
    """Whether a workspace allocates the buffer: some call of it can select it
    (``table`` defaults to PETIT_PERSISTENT_OUTPUT_REGIONS)."""
    if forced is _SWITCH:
        forced = kPersistentOutputForced
    if forced is False or not can_run(geometry):
        return False
    if forced:
        return True
    key = region_key(world_size, 1, geometry)
    return any(
        row.impl != MAIN
        and row.shape == key.shape
        and row.layout in ("*", key.layout)
        and row.platform in ("*", key.platform)
        for row in (table or PETIT_PERSISTENT_OUTPUT_REGIONS).rows
    )


def selected(
    key: RegionKey,
    *,
    captured: bool,
    finalized: bool,
    forced=_SWITCH,
    table: RegionTable | None = None,
) -> bool:
    """Whether a call writes the persistent rows instead of zeroing new ones:
    a captured, finalized call of 1 to PERSISTENT_OUTPUT_MAX_ROWS rows of a
    geometry it can run at, where the table (``table``, default
    PETIT_PERSISTENT_OUTPUT_REGIONS) or its forcing switch selects it."""
    if forced is _SWITCH:
        forced = kPersistentOutputForced
    if not (captured and finalized and can_run(key.shape)):
        return False
    if not 1 <= key.rows <= PERSISTENT_OUTPUT_MAX_ROWS:
        return False
    return (table or PETIT_PERSISTENT_OUTPUT_REGIONS).resolve(key, forced) != MAIN


def allocate_rows(
    model_dim: int, device: torch.device, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """The zero-initialised buffer; allocate it outside any graph capture."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Petit's persistent output rows must be allocated before capture"
        )
    return torch.zeros(
        (PERSISTENT_OUTPUT_MAX_ROWS, int(model_dim)), dtype=dtype, device=device
    )
