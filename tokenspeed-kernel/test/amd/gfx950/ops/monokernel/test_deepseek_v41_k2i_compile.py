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
"""Compile the K2i launch (``deepseek_v41/k2i.py`` ``k2i_kernel``: the
indexer's score and selection of an index source layer) for gfx950 without
an AMD GPU, for the three layer kinds (Full: layers 2, 8, 14; the candidate
source: 20, Full plus the candidate blocks; Reindex: 24-36) at the row
counts the GPU test runs, and check its plans and that it does not spill.
The indexer's heads are replicated on every rank (32 at TP2 and TP4 alike),
so the launch has no tensor-parallel dimension: TP2 and TP4 run the same
build. ``--registers`` prints the register table (VGPR, SGPR, spills,
scratch, LDS) a build; ``--asm DIR`` writes each build's AMDGCN and prints
its score stage's ``s_waitcnt vmcnt`` counts; ``--isa DIR`` writes the regular
``gluon_dsv41_index_topk_select_gfx950``'s AMDGCN for each launch variant
its launchers use (to show that moving its body into
``index_topk_select_program`` left its instructions unchanged; compare two
such directories with ``test_deepseek_v41_attn_compile.py --compare``).
Imports only ``tokenspeed_kernel_amd``, so it also runs as a plain script."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from test_deepseek_v41_attn_compile import LAST_LDS, _build, instructions
from test_deepseek_v41_front_compile import _isa_counts
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import indexer

if __name__ == "__main__" and sys.argv[1:2] == ["--isa"]:
    k2i = None  # --isa builds only the regular select kernel (any revision)
else:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2i

# K2iOperands' field types, in order (int32 tables, lengths and candidates).
K2I_TYPES = (
    *("*bf16", "*bf16", "*u8", "*i32", "*i32", "*i32", "*fp32"),
    *("*i32", "*i32", "*i32", "*i32"),
)
SCALARS = {
    "table_stride": "i32",
    "table_width": "i32",
    "num_pages": "i32",
    "page_stride": "i64",
    "cap": "i32",
    "host_cols": "i32",
    "take": "i32",
    "block_topk": "i32",
    "block_take": "i32",
    "q_stride_t": "i32",
    "q_stride_h": "i32",
    "w_stride_t": "i32",
    "w_stride_h": "i32",
}
KINDS = ("full", "source", "reindex")
ROWS = [1, 6, 12]
# Full logits widths: a 1M-row page-table capacity (16 slices from 16 rows
# down) and a short table (one slice); Reindex scores 2048 x 8 candidates.
FULL_WIDTHS = (1 << 20, 4096)


def default_chain(rows: int) -> int:
    """The served steps' request chain: DSpark verify steps of 6 tokens a
    request from 6 rows, decode steps (one row a request) below."""
    return 6 if rows % 6 == 0 else 1


def build_config(
    rows: int, kind: str, width: int | None = None, chain: int | None = None
) -> dict:
    """The constants a ``kind`` launch of ``rows`` rows compiles with."""
    if kind == "reindex":
        width = k2i.CANDIDATE_BLOCKS * 8
    elif width is None:
        width = FULL_WIDTHS[0]
    chain = default_chain(rows) if chain is None else chain
    cfg = k2i.config(rows, width, kind == "reindex", chain)
    blocks = kind == "source"
    block_topk = min(k2i.CANDIDATE_BLOCKS, width // 8) if kind == "source" else 0
    return {
        "width": width,
        "plan": k2i.k2i_plan(rows, cfg["NS"], cfg["G"], cfg["T"], blocks),
        "NS": cfg["NS"],
        "G": cfg["G"],
        "T": cfg["T"],
        "CANDIDATES": k2i.CANDIDATE_BLOCKS if kind == "reindex" else -1,
        "BLOCKS": blocks,
        "TOPK_B": k2i.block_topk_capacity(max(block_topk, 1)),
        "VEC": width % 4 == 0,
        "BVEC": (width // 8) % 4 == 0,
        "MVEC": (cfg["NS"] * block_topk) % 4 == 0,
        "HEADS_IN": 32,
    }


def compile_k2i(
    rows: int,
    kind: str,
    width: int | None = None,
    chain: int | None = None,
    only: tuple[str, ...] | None = None,
    listing: list | None = None,
) -> dict[str, int]:
    """k2i_kernel for ``kind`` at ``rows``: no VGPR spill, no scratch, LDS
    within the CU's 160 KB. Scalar registers spill to VGPR lanes (no
    memory) in the selection stages, as they do in the regular select kernel
    whose body those stages run (``test_regular_select_compiles`` prints
    its counts: 22 to 31 SGPRs spilled at 16 waves). ``only``: build those
    stages alone (``Plan.only``); ``listing``: append the AMDGCN to it."""
    cfg = build_config(rows, kind, width, chain)
    plan = cfg["plan"] if only is None else cfg["plan"].only(only)
    signature = {
        "scratch": "*i64",
        "step": "*i32",
        "operands": K2I_TYPES,
        **SCALARS,
    }
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        **{k: cfg[k] for k in ("NS", "G", "T", "CANDIDATES", "BLOCKS", "TOPK_B")},
        **{k: cfg[k] for k in ("VEC", "BVEC", "MVEC", "HEADS_IN")},
    }
    options = {
        "num_warps": k2i.NUM_WARPS,
        "enable_fp_fusion": False,
        **extern_compile_options(),
    }
    asm = _build(k2i.k2i_kernel, signature, constants, options)
    if listing is not None:
        listing.append(asm)
    counts = _isa_counts(asm)
    counts["lds_bytes"] = LAST_LDS[0]
    assert counts["vgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    assert counts["lds_bytes"] <= 160 * 1024, counts
    return counts


# The regular select kernel's launch variants: (name, TOPK, HAS_CANDIDATES,
# HAS_LIMITS, SPLIT, COL_MAP), as launch_gluon_dsv41_index_topk_select_gfx950
# (Full, Reindex), launch_gluon_dsv41_index_topk_select_split_gfx950 (its two
# launches) and launch_gluon_dsv41_index_block_select_gfx950 run it.
SELECT_VARIANTS = [
    ("full", 512, False, True, False, False),
    ("reindex", 512, True, False, False, False),
    ("split-full", 512, False, True, True, False),
    ("split-reindex", 512, False, False, True, False),
    ("merge-full", 512, False, False, False, True),
    ("merge-reindex", 512, True, False, False, True),
    ("blocks", 2048, False, True, False, False),
]


def regular_select_isa(variant) -> str:
    """The regular select kernel as its launchers specialize it."""
    name, topk, candidates, limits, split, col_map = variant
    fn = indexer.gluon_dsv41_index_topk_select_gfx950
    pointers = {
        "logits": "*fp32",
        "candidates": "*i32" if candidates else "*fp32",
        "row_limits": "*i32" if limits else "*fp32",
        "row_out": "*i32",
        "row_lens": "*i32",
        "val_out": "*fp32",
        "col_map": "*i32" if col_map else "*fp32",
    }
    ints = (
        "logits_stride",
        "cand_stride",
        "out_stride",
        "row_limits_stride",
        "width",
        "topk",
        "take",
        "map_stride",
        "slice_cols",
    )
    signature = {**pointers, **{n: "i32" for n in ints}}
    signature = {n: signature[n] for n in fn.arg_names if n in signature}
    constants = {
        "TOPK": topk,
        "HAS_CANDIDATES": candidates,
        "HAS_LIMITS": limits,
        "SPLIT": split,
        "COL_MAP": col_map,
        "RADIX_BITS": 11,
        "NUM_WARPS": 16,
        "REGION": 512,
        "SEGMENT": 256,
        "VEC": True,
    }
    return _build(fn, signature, constants, {"num_warps": 16})


def test_k2i_plans():
    for rows in ROWS + [48]:
        for kind in KINDS:
            cfg = build_config(rows, kind)
            plan = cfg["plan"]
            names = [s.name for s in plan.stages]
            expect = ["pack", "score", "select_part", "select_merge"]
            if kind == "source":
                expect = ["pack", "score", "select_part", "block_max"]
                expect += ["select_merge", "block_part", "block_merge"]
            assert names == expect, names
            score = plan.stage("score")
            assert score.tasks == rows // cfg["G"] * cfg["T"] <= plan.grid
            assert cfg["G"] == (1 if kind == "reindex" else default_chain(rows))
            assert plan.stage("select_part").tasks == rows * cfg["NS"]
            assert plan.scratch_pairs <= k2i.scratch_pairs()


def test_k2i_slices_follow_the_regular_split_select():
    # The regular launcher: split_select_slices_gfx950, then the slices of a
    # 256-multiple slice width.
    assert k2i.config(6, 1 << 20, False)["NS"] == 16
    assert k2i.config(12, 1 << 20, False)["NS"] == 16
    assert k2i.config(1, 4096, False)["NS"] == 1
    assert k2i.config(6, 16384, True, 6) == {
        "NS": 2,
        "slice_cols": 8192,
        "G": 1,
        "T": 42,
    }
    assert k2i.config(6, 1 << 20, False, 6)["G"] == 6
    assert k2i.config(6, 1 << 20, False, 6)["T"] == 256
    assert k2i.config(12, 1 << 20, False, 6)["T"] == 128
    assert k2i.config(8, 1 << 20, False, 6)["G"] == 1
    assert k2i.config(48, 1 << 20, False)["NS"] == 5


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("rows", ROWS)
def test_k2i_kernel_compiles(rows, kind):
    compile_k2i(rows, kind)


@pytest.mark.parametrize("kind", ("full", "source"))
def test_k2i_kernel_compiles_one_slice(kind):
    compile_k2i(6, kind, FULL_WIDTHS[1])


@pytest.mark.parametrize("kind", ("full", "source"))
@pytest.mark.parametrize("rows", [6, 12])
def test_k2i_kernel_compiles_ungrouped(rows, kind):
    """Decode steps of 6 and 12 requests (one row each: no shared tables)."""
    compile_k2i(rows, kind, chain=1)


@pytest.mark.parametrize("variant", SELECT_VARIANTS, ids=lambda v: v[0])
def test_regular_select_compiles(variant):
    counts = _isa_counts(regular_select_isa(variant))
    assert counts["vgpr_spill_count"] == counts["scratch_bytes"] == 0, counts


def registers() -> None:
    """``--registers``: the register table of every K2i build (TP2 and TP4
    run the same build: the index heads are replicated)."""
    head = "| launch | TP | rows | NS; G x T | VGPR | SGPR | VGPR spill | SGPR spill |"
    print(head + " scratch B | LDS B |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for kind in KINDS:
        for rows in ROWS:
            cfg = build_config(rows, kind)
            c = compile_k2i(rows, kind)
            print(
                f"| K2i {kind} | 2, 4 | {rows} | {cfg['NS']}; {cfg['G']} x {cfg['T']} | "
                f"{c['vgpr_count']} | {c['sgpr_count']} | {c['vgpr_spill_count']} | "
                f"{c['sgpr_spill_count']} | {c['scratch_bytes']} | "
                f"{c['lds_bytes']} |",
                flush=True,
            )


def asm(out: Path) -> None:
    """``--asm DIR``: each K2i build's AMDGCN (``<kind>-r<rows>.s``) and its
    score stage alone (``<kind>-r<rows>-score.s``), with the score stage's
    ``s_waitcnt vmcnt`` counts (how many loads stay in flight at each wait;
    ``vmcnt(0)`` drains them all)."""
    import re

    out.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        for rows in ROWS:
            for suffix, only in (("", None), ("-score", ("score",))):
                listing = []
                compile_k2i(rows, kind, only=only, listing=listing)
                path = out / f"{kind}-r{rows}{suffix}.s"
                path.write_text(listing[0])
                waits = sorted(
                    int(n) for n in re.findall(r"s_waitcnt vmcnt\((\d+)\)", listing[0])
                )
                print(f"{path} vmcnt waits {waits}" if suffix else f"{path}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--asm":
        asm(Path(sys.argv[2]))
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == "--isa":
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for variant in SELECT_VARIANTS:
            asm = regular_select_isa(variant)
            path = out / f"select-{variant[0]}.txt"
            path.write_text("\n".join(instructions(asm)) + "\n")
            print(f"{path} {len(instructions(asm))} instructions")
        sys.exit(0)
    if len(sys.argv) == 2 and sys.argv[1] == "--registers":
        registers()
        sys.exit(0)
    test_k2i_plans()
    test_k2i_slices_follow_the_regular_split_select()
    print("k2i plans ok")
    for variant in SELECT_VARIANTS:
        print(f"regular select {variant[0]} {_isa_counts(regular_select_isa(variant))}")
    for kind in KINDS:
        for rows in ROWS:
            print(f"k2i_kernel {kind} rows={rows} {compile_k2i(rows, kind)}")
