# Copyright (c) 2026 LightSeek Foundation
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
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

"""Where the DeepSeek V4.1 DEP8 MXFP8 dense GEMM tables run by default.

DeepSeek V4.1 Flash at DEP8 (attention TP 1 at 64 heads, the dense
projections whole on every GPU) pads its decode GEMMs to 257-1,024 rows
(6 x the DP-padded request count; 426, 492 and 570 at C=1,024's p10 / p50 /
p90) and its prompt-carrying steps to up to 32,768. At those shapes the
DEP8 C=1,024 campaign measured four changes to main's MXFP8 GEMMs:

- the DEP8 tile tables (T1b): decode-kernel buckets above 256 rows
  (``DEP8_DECODE_CONFIGS``) and smaller large-tile tiles with K splits
  (``DEP8_NATIVE_CONFIGS``) in place of main's 256x256 tile;
- the decode kernel's UE8M0 scales staged through LDS (T1c), copied up to
  eight K tiles at a time (T5a);
- the 256x256 tile's K walk through buffer descriptors and its per-quadrant
  stores (T5b).

``DEP8_MXFP8_REGIONS`` says, per ``(N, K)`` and launched rows, which of them
run: ``TABLES`` (this module's tile entry, with the launch options),
``LAUNCH`` (main's tile with the launch options: T1c and T5a where the decode
kernel runs, T5b where the 256x256 tile does) or ``MAIN`` (main's tile and
launch). Each row's range is a range r2-kref timed (rows 426, 492, 570 and
32,768) or the triage round's edge timings found faster beyond their
repetitions' spread (r3-gputests E3: 288, 336, 384, 800, 960 and 1,024
rows) or the kernel window's ramp rows found faster (r2-kwin: 120, 150, 180,
210 and 240 rows), bridging untimed rows only between faster timed rows; a
row a timed case left unresolved or slower runs main's, so the entries
outside the rows stay in the tables without running by default. Up to 256
rows the tables hold no entry (their decode buckets start at 512 rows, their
large-tile ranges at 257), so there the forced tables run main's tile with
the launch options: ``LAUNCH``. ``TOKENSPEED_DSV41_MXFP8_DEP8`` (``SWITCH``,
read once at import) forces the tables: unset, the regions; "1", ``TABLES``
at every shape and row (every entry, the launch options wherever a launch
allows them); "0", main everywhere.
"""

from __future__ import annotations

from tokenspeed_kernel.regions import (
    MAIN,
    RegionKey,
    RegionRow,
    RegionTable,
    Span,
    platform_tag,
)

SWITCH = "TOKENSPEED_DSV41_MXFP8_DEP8"
# The DEP8 tile entry for the shape and rows, with the launch options.
TABLES = "dep8_tables"
# main's tile with the launch options (LDS-staged scales in chunks on the
# decode kernel, descriptor walk and quadrant stores on the 256x256 tile).
LAUNCH = "dep8_launch"

# Decode-kernel configs (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N,
# NUM_BUFFERS, SPLIT_K, NUM_XCDS) by (N, K) and M bucket, over main's
# decode._DECODE_CONFIGS where TABLES runs. Swept on MI355X under HIP graph
# replay after the benchmark's 256 MiB cache clear (the decode-tile sweep,
# gfx950-dsv41-dep8-decode-tiles.json; dsv41-mi355-dep8-token-time r3-mxfp8):
# each is faster than the large-tile kernel at every row measured in its
# bucket. The shared expert down's and DSpark context_wkv's 512 buckets run
# 128x64 tiles on two waves (context_wkv's in place of main's one-wave
# 32x64x128); with the scales copied in chunks the sweep picked wq_a_wkv's
# 768 and 1,024 and context_wkv's 1,024 buckets on 128x64x128 tiles of 2x2
# waves and wo_b's 768 bucket on a 128x128x128 tile of 2x4 waves.
DEP8_DECODE_CONFIGS: dict[
    tuple[int, int], dict[int, tuple[int, int, int, int, int, int, int, int]]
] = {
    # wq_a_wkv
    (1792, 5120): {
        768: (128, 64, 128, 2, 2, 4, 1, 8),
        1024: (128, 64, 128, 2, 2, 4, 1, 8),
    },
    # shared expert down
    (5120, 2304): {512: (128, 64, 128, 2, 1, 3, 1, 8)},
    # DSpark context_wkv
    (1536, 5120): {
        512: (128, 64, 256, 2, 1, 3, 2, 8),
        1024: (128, 64, 128, 2, 2, 4, 1, 8),
    },
    # wo_b
    (5120, 8192): {768: (128, 128, 128, 2, 4, 4, 1, 8)},
}

# Large-tile (gluon_mm_mxfp8_gfx950) launches by (N, K): inclusive row ranges
# and (BLOCK_M, BLOCK_N, SPLITS) in place of main's 256x256 tile with the cost
# model's splits. 128-row tiles with K split so a wave stays at most 256
# workgroups replace 256x256 tiles whose 40-60 tiles underfill the 256 CUs or
# split K 3-4 ways. Swept on MI355X under HIP graph replay
# (gfx950-dsv41-dep8-dense suite, decode_config / large_tile_config cases);
# each range is faster than main's policy at every row measured in it. Where
# the decode kernel's buckets cover a shape's rows it wins by registry
# priority, so no range lists them.
DEP8_NATIVE_CONFIGS: dict[
    tuple[int, int], tuple[tuple[int, int, tuple[int, int, int]], ...]
] = {
    # wq_b: from 769 rows the 256x256 grid is faster again.
    (32768, 1280): ((513, 768, (128, 256, 1)),),
    # wo_b (513-768 rows: the decode kernel).
    (5120, 8192): (
        (257, 384, (128, 256, 4)),
        (385, 512, (128, 256, 3)),
        (769, 1024, (128, 256, 1)),
    ),
    # Indexer wq_b. Up to 512 rows the decode kernel serves it.
    (4096, 1280): ((513, 1024, (128, 64, 1)),),
    # Shared expert gate_up (the DSpark draft's too).
    (4608, 5120): (
        (257, 384, (128, 256, 4)),
        (385, 512, (128, 256, 3)),
        (513, 768, (128, 256, 2)),
        (769, 896, (128, 128, 1)),
        (897, 1024, (128, 256, 1)),
    ),
    # Shared expert down. Up to 512 rows the decode kernel serves it; above,
    # 128x256 at every row (mm.SHARED_DOWN_BESIDE_PETIT_RULE).
    (5120, 2304): ((513, 1024, (128, 256, 1)),),
    # DSpark context_wkv. Up to 512 and at 769-1,024 rows the decode kernel
    # serves it.
    (1536, 5120): (
        (513, 640, (128, 64, 2)),
        (641, 768, (128, 256, 5)),
    ),
    # Engram wkv: from 641 rows the 256x256 grid is as fast.
    (25600, 6144): ((513, 640, (128, 256, 1)),),
    # DSpark main_proj.
    (5120, 15360): (
        (257, 384, (128, 256, 4)),
        (385, 512, (128, 256, 3)),
    ),
}

# r2-kref "MXFP8 dense GEMM": a step's 211 GEMMs at the DEP8 C=1,024 served
# shapes, main against the port as served (all four parts), and each part off
# against all on (> 1: the part is faster), 5 repetitions round-robin.
_KREF = "r2-kref MXFP8 dense GEMM"
_DECODE_512 = (
    f"{_KREF}: main -> port 0.852 [0.838, 0.861] at 426 rows, 0.848 [0.834, "
    "0.854] at 492 (bucket 257-512); T1b off 1.085 / 1.086, T1c off 1.048 / "
    "1.043"
)
_NATIVE_385 = (
    f"{_KREF}: main -> port 0.852 at 426 rows, 0.848 at 492 (range 385-512); "
    "T1b off 1.085 / 1.086"
)
_TILE_768 = (
    f"{_KREF}: main -> port 0.742 [0.738, 0.751] at 570 rows (bucket or range "
    "to 768, the largest graph C=1,024 replays); T1b off 1.214, T1c off 1.372, "
    "T5a off 1.124"
)
_TILE_640 = (
    f"{_KREF}: main -> port 0.742 [0.738, 0.751] at 570 rows (range "
    "513-640); T1b off 1.214"
)
_SCALES_512 = (
    f"{_KREF}: main's decode tile with LDS-staged scales, T1c off 1.048 "
    "[1.042, 1.057] at 426 rows, 1.043 at 492 (bucket 257-512); T5a off "
    "1.002 / 1.001 (overlap; part of the same LDS path)"
)
_T5B = (
    f"{_KREF}: the 256x256 tile's descriptor walk and quadrant stores (T5b), "
    "off 1.016 [1.008, 1.024] at 426 rows, 1.019 at 492, 1.002 at 570 "
    "(overlap), 1.050 at 32,768; main -> port 0.954 [0.948, 0.962] at 32,768"
)
_SCREEN = "; screen gemm-b x1.02079 (r2c-screens-s2)"
# r3-gputests E3: each projection alone at the edge rows, the port
# (TOKENSPEED_DSV41_MXFP8_DEP8=1) against main (=0), 5 repetitions
# round-robin on one GPU; port / main of the medians [the repetitions'
# bounds]. Rows between a timed row and the next faster one are bridged.
_E3 = "r3-gputests E3"
_WQ_A_LOW = (
    f"{_E3}: 288 rows 0.967 [0.957, 0.989], 336 0.958 [0.948, 0.997]; 384 "
    "unresolved 0.982 [0.962, 1.003] (main's)"
)
_WQ_A_HIGH = (
    f"{_E3}: 800 rows 0.574 [0.567, 0.588], 960 0.580 [0.569, 0.590], 1,024 "
    "0.608 [0.604, 0.622] (769-799 bridged)"
)
_WQ_B_LOW = (
    f"{_E3}: 288 rows 0.956 [0.928, 0.981], 336 0.946 [0.931, 0.964], 384 "
    "0.951 [0.938, 0.971] (385-425 bridged to r2-kref's 426)"
)
_WO_B = (
    f"{_E3}: 288 rows 0.774 [0.761, 0.801], 336 0.779 [0.750, 0.801], 384 "
    "0.770 [0.734, 0.795]; 800 0.812 [0.795, 0.868], 960 0.790 [0.777, "
    "0.844], 1,024 0.706 [0.684, 0.806] (769-799 bridged)"
)
_IDX_WQ_B_LOW = (
    f"{_E3}: 288 rows 0.977 [0.942, 1.039], 336 0.975 [0.950, 1.026], 384 "
    "0.963 [0.954, 1.018] unresolved (257-425 main's)"
)
_IDX_WQ_B_HIGH = (
    f"{_E3}: 800 rows 0.636 [0.625, 0.668], 960 0.649 [0.638, 0.671], 1,024 "
    "0.642 [0.632, 0.672] (769-799 bridged)"
)
_GATE_UP = (
    f"{_E3}: 288 rows 0.754 [0.751, 0.771], 336 0.755 [0.745, 0.767], 384 "
    "0.761 [0.755, 0.777]; 800 0.672 [0.662, 0.687], 960 0.614 [0.603, "
    "0.640], 1,024 0.630 [0.612, 0.667] (769-799 bridged)"
)
_DOWN = (
    f"{_E3}: 288 rows 0.497 [0.488, 0.508], 336 0.531, 384 0.569; 800 0.691 "
    "[0.683, 0.702], 960 0.699 [0.688, 0.707], 1,024 0.698 [0.687, 0.713] "
    "(769-799 bridged)"
)
_CONTEXT_HIGH = (
    f"{_E3}: 800 rows 0.629 [0.625, 0.644], 960 0.635 [0.621, 0.654], 1,024 "
    "0.674 [0.662, 0.687] (769-799 bridged)"
)
_ENGRAM_HIGH = (
    f"{_E3}: 800 rows 0.978 [0.957, 0.997], 960 0.982 [0.957, 0.999]; 1,024 "
    "unresolved 0.992 [0.939, 1.023] (main's)"
)
_MAIN_PROJ_LOW = (
    f"{_E3}: 288 rows 0.840 [0.826, 0.869], 336 0.847 [0.815, 0.878], 384 "
    "0.887 [0.863, 0.897]"
)
_MAIN_PROJ_HIGH = (
    f"{_E3}: 800 rows 0.940 [0.917, 0.950], 960 0.967 [0.950, 0.995]; 1,024 "
    "unresolved 0.986 [0.968, 1.004] (main's)"
)

# r2-kwin (dsv41-mi355-dep8-catch-up-vllm): the decode ramp's rows, each
# projection alone, the forced tables (TOKENSPEED_DSV41_MXFP8_DEP8=1) against
# the served regions (main's path at these rows), 5 repetitions round-robin on
# one GPU at r1-ts-matched-H's served shapes; tables / served of the medians
# [the repetitions' bounds]. 120-240 rows hold no DEP8 entry, so the forced
# tables ran main's tile with the launch options (LAUNCH) there. 241-287 no
# case timed: main's.
_KWIN = "r2-kwin ramp rows"
_KWIN_WQ_B = (
    f"{_KWIN}: 120 rows 0.973 [0.888, 0.993], 150 0.883 [0.832, 0.900], 180 "
    "0.861 [0.827, 0.884], 210 0.839 [0.811, 0.862], 240 0.870 [0.839, 0.880]"
)
_KWIN_WO_B = (
    f"{_KWIN}: 120 rows 0.614 [0.581, 0.633], 150 0.791 [0.749, 0.805], 180 "
    "0.709 [0.690, 0.743], 210 0.539 [0.530, 0.557], 240 0.578 [0.573, 0.595]"
)
_KWIN_GATE_UP = (
    f"{_KWIN}: 120 rows 0.644 [0.623, 0.661], 150 0.805 [0.779, 0.824], 180 "
    "0.723 [0.697, 0.743], 210 0.587 [0.573, 0.599], 240 0.620 [0.604, 0.630]"
)
_KWIN_DOWN = (
    f"{_KWIN}: 120 rows 0.915 [0.893, 0.946], 150 0.924 [0.895, 0.964], 180 "
    "0.900 [0.853, 0.971], 210 0.807 [0.759, 0.875], 240 0.829 [0.778, 0.926]"
)
_KWIN_CONTEXT = (
    f"{_KWIN}: 120 rows 0.898 [0.870, 0.915]; 150 1.000 [0.919, 1.089], 180 "
    "0.998, 210 1.010, 240 1.021 unresolved (main's)"
)
_KWIN_ENGRAM = (
    f"{_KWIN}: 120 rows 0.918 [0.892, 0.944], 150 0.927 [0.885, 0.969], 180 "
    "0.923 [0.877, 0.963]; 210 0.981 [0.926, 1.051], 240 0.973 [0.931, 1.042] "
    "unresolved (main's)"
)
_KWIN_MAIN_PROJ = (
    f"{_KWIN}: 120 rows 0.873 [0.860, 0.890], 150 0.893 [0.856, 0.909], 180 "
    "0.873 [0.839, 0.919], 210 0.885 [0.835, 0.952], 240 0.934 [0.829, 0.956]"
)


def _row(
    impl: str,
    shape: tuple[int, int],
    lo: int,
    hi: int,
    evidence: str,
    screen: bool = True,
):
    """A gfx950 row; ``screen``: the r2c-screens-s2 screen of the rows
    r2-kref and E3 timed (not of r2-kwin's ramp rows)."""
    return RegionRow(
        impl,
        platform="gfx950",
        model="*",
        rows=Span(lo, hi),
        shape=shape,
        evidence=evidence + (_SCREEN if screen else ""),
    )


# DeepSeek V4.1 Flash's dense projections at attention TP 1 (64 heads a rank;
# wq_b's 32,768 = 64 x 512), by (N, K). Rows a shape does not list run main's.
DEP8_MXFP8_REGIONS = RegionTable(
    name="mxfp8_dep8",
    switch=SWITCH,
    forced_impl=TABLES,
    rows=(
        # wq_a_wkv: main's 512 bucket with LDS scales (384 rows main's); the
        # 768 and 1,024 buckets; main's 256x256 tile with T5b above.
        _row(LAUNCH, (1792, 5120), 257, 383, f"{_SCALES_512}; {_WQ_A_LOW}"),
        _row(LAUNCH, (1792, 5120), 385, 512, f"{_SCALES_512}; {_WQ_A_LOW}"),
        _row(TABLES, (1792, 5120), 513, 1024, f"{_TILE_768}; {_WQ_A_HIGH}"),
        _row(LAUNCH, (1792, 5120), 1025, 32768, _T5B),
        # wq_b: the launch options at 120-240 and 288-512; 128x256 split 1 at
        # 513-768; the 256x256 tile with T5b.
        _row(LAUNCH, (32768, 1280), 120, 240, _KWIN_WQ_B, screen=False),
        _row(LAUNCH, (32768, 1280), 288, 512, f"{_T5B}; {_WQ_B_LOW}"),
        _row(TABLES, (32768, 1280), 513, 768, _TILE_768),
        _row(LAUNCH, (32768, 1280), 769, 32768, _T5B),
        # wo_b: the launch options at 120-240; 128x256 split 4 and 3 at
        # 288-512, the decode 768 bucket, 128x256 split 1 at 769-1,024.
        _row(LAUNCH, (5120, 8192), 120, 240, _KWIN_WO_B, screen=False),
        _row(
            TABLES,
            (5120, 8192),
            288,
            1024,
            f"{_NATIVE_385}; {_TILE_768}; {_WO_B}",
        ),
        _row(LAUNCH, (5120, 8192), 1025, 32768, _T5B),
        # Indexer wq_b: main's 512 bucket with LDS scales at 426-512; 128x64
        # at 513-1,024.
        _row(LAUNCH, (4096, 1280), 426, 512, f"{_SCALES_512}; {_IDX_WQ_B_LOW}"),
        _row(TABLES, (4096, 1280), 513, 1024, f"{_TILE_768}; {_IDX_WQ_B_HIGH}"),
        _row(LAUNCH, (4096, 1280), 1025, 32768, _T5B),
        # Shared expert gate_up: the launch options at 120-240; 128x256 split
        # 4, 3 and 2; 128x128 and 128x256 split 1 at 769-1,024.
        _row(LAUNCH, (4608, 5120), 120, 240, _KWIN_GATE_UP, screen=False),
        _row(
            TABLES,
            (4608, 5120),
            288,
            1024,
            f"{_NATIVE_385}; {_TILE_768}; {_GATE_UP}",
        ),
        _row(LAUNCH, (4608, 5120), 1025, 32768, _T5B),
        # Shared expert down: the launch options at 120-240; the decode 512
        # bucket; 128x256 at 513-1,024.
        _row(LAUNCH, (5120, 2304), 120, 240, _KWIN_DOWN, screen=False),
        _row(
            TABLES,
            (5120, 2304),
            257,
            1024,
            f"{_DECODE_512}; {_TILE_768}; {_DOWN}",
        ),
        _row(LAUNCH, (5120, 2304), 1025, 32768, _T5B),
        # DSpark context_wkv: the launch options at 120; the decode 512
        # bucket; 128x64 split 2 at 513-640; the decode 1,024 bucket at
        # 769-1,024.
        _row(LAUNCH, (1536, 5120), 120, 120, _KWIN_CONTEXT, screen=False),
        _row(TABLES, (1536, 5120), 257, 640, f"{_DECODE_512}; {_TILE_640}"),
        _row(LAUNCH, (1536, 5120), 641, 768, _T5B),
        _row(TABLES, (1536, 5120), 769, 1024, _CONTEXT_HIGH),
        _row(LAUNCH, (1536, 5120), 1025, 32768, _T5B),
        # Engram wkv: the launch options at 120-180; 128x256 split 1 at
        # 513-640 (1,024 rows main's).
        _row(LAUNCH, (25600, 6144), 120, 180, _KWIN_ENGRAM, screen=False),
        _row(LAUNCH, (25600, 6144), 426, 512, _T5B),
        _row(TABLES, (25600, 6144), 513, 640, _TILE_640),
        _row(LAUNCH, (25600, 6144), 641, 1023, f"{_T5B}; {_ENGRAM_HIGH}"),
        _row(LAUNCH, (25600, 6144), 1025, 32768, f"{_T5B}; {_ENGRAM_HIGH}"),
        # DSpark main_proj: the launch options at 120-240; 128x256 split 4
        # and 3 at 288-512 (1,024 rows main's).
        _row(LAUNCH, (5120, 15360), 120, 240, _KWIN_MAIN_PROJ, screen=False),
        _row(TABLES, (5120, 15360), 288, 512, f"{_NATIVE_385}; {_MAIN_PROJ_LOW}"),
        _row(LAUNCH, (5120, 15360), 513, 1023, f"{_T5B}; {_MAIN_PROJ_HIGH}"),
        _row(LAUNCH, (5120, 15360), 1025, 32768, f"{_T5B}; {_MAIN_PROJ_HIGH}"),
    ),
)

# The forcing switch, read once at import (None: the regions decide).
FORCED = DEP8_MXFP8_REGIONS.forced()
PLATFORM = platform_tag()


def key(n: int, k: int, rows: int) -> RegionKey:
    """The table's key of an ``[rows, K] x [N, K]`` launch on this platform."""
    return RegionKey(
        platform=PLATFORM, model="any", layout="any", rows=rows, shape=(n, k)
    )


def resolve(n: int, k: int, rows: int) -> str:
    """``TABLES``, ``LAUNCH`` or ``MAIN`` for an ``[rows, K] x [N, K]``
    launch under ``FORCED``; ``rows`` are the launched (graph-padded) rows.

    "1" runs ``TABLES`` everywhere, the ``LAUNCH`` rows included: ``LAUNCH``
    is the tables' launch options on main's tile, a part of ``TABLES``, so
    forcing the tables on forces every entry (``RegionTable.resolve`` would
    keep a row's own implementation inside it)."""
    if FORCED:
        return TABLES
    return DEP8_MXFP8_REGIONS.resolve(key(n, k, rows), FORCED)


def uses_tables(n: int, k: int, rows: int) -> bool:
    """Whether the DEP8 tile entries apply to this launch."""
    return resolve(n, k, rows) == TABLES


def uses_launch_options(n: int, k: int, rows: int) -> bool:
    """Whether the DEP8 launch options (LDS-staged scales in chunks, the
    256x256 tile's descriptor walk and quadrant stores) apply."""
    return resolve(n, k, rows) != MAIN


__all__ = [
    "DEP8_DECODE_CONFIGS",
    "DEP8_MXFP8_REGIONS",
    "DEP8_NATIVE_CONFIGS",
    "FORCED",
    "LAUNCH",
    "SWITCH",
    "TABLES",
    "key",
    "resolve",
    "uses_launch_options",
    "uses_tables",
]
