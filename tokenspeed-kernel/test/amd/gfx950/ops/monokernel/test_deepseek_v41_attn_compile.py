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

"""Compile K2's selected attention launch (``deepseek_v41/k2.py``
``attn_kernel``) for gfx950 without an AMD GPU, at the row counts and
selection widths the GPU tests run, and check its plan, that it does not
spill, and that ``selected.py``'s regular kernels still compile. Imports only
``tokenspeed_kernel_amd``, so it also runs as a plain script on a host whose
GPUs are busy (``python3 <this file>``); ``--isa DIR`` also writes the
regular kernels' AMDGCN (used to show that moving their bodies into
``selected_split_program`` / ``selected_reduce_program`` left the
instructions unchanged); ``--mono-isa DIR`` writes those of the monokernel
launches a change to shared stages may reach (``mono_isa``), and with
``MONO_ISA_EXPERTS_ALL=1`` ``experts_kernel`` at every row count of
``test_deepseek_v41_experts_compile.py`` at 1 and 4 ranks instead of its
default experts builds; ``--compare BASE NEW`` compares two such directories;
``--moe-registers`` prints the register table of the chained K2 with the MoE
(``attn_wo_plan(moe=True)``) beside the step-4 K2's, ``--moe-plan`` its
stages and scratch."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from test_deepseek_v41_front_compile import _isa_counts
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

if __name__ == "__main__" and sys.argv[1:2] in (["--isa"], ["--compare"]):
    attn = k2 = wo = None  # --isa builds only selected.py's kernels (any revision)
else:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        attn,
        k2,
        wo,
    )

TARGET = triton.backends.compiler.GPUTarget("hip", "gfx950", 64)
HEADS = 64  # rope_pad_query's padded heads at every TP of this model

# AttnOperands' field types, in order.
ATTN_TYPES = (
    *("*bf16", "*u8", "*i32", "*i32", "*u8", "*i32", "*i32", "*fp32", "*bf16"),
    *("*fp32", "*fp32", "*fp32", "*i32", "*i32", "*i64", "*fp32"),
)
# The regular kernel's (and attn_kernel's) runtime scalars, in order.
SCALARS = {
    "stride_q_t": "i64",
    "stride_q_h": "i64",
    "swa_page_stride": "i64",
    "swa_slot_stride": "i64",
    "swa_width": "i32",
    "global_page_stride": "i64",
    "global_slot_stride": "i64",
    "global_width": "i32",
    "stride_o_t": "i64",
    "stride_o_h": "i64",
    "softmax_scale": "fp32",
    "swa_capacity": "i32",
    "global_capacity": "i32",
    "num_heads": "i32",
}


def _attrs(fn, signature):
    """The specialization a GPU launch gives these arguments: every pointer
    (torch allocations) and every integer (all strides, widths, capacities
    and head counts here are multiples of 16) is divisible by 16."""
    attrs = {}
    for name, ty in signature.items():
        index = fn.arg_names.index(name)
        types = ty if isinstance(ty, tuple) else (ty,)
        for j, t in enumerate(types):
            path = (index, j) if isinstance(ty, tuple) else (index,)
            if t.startswith("*") or t in ("i32", "i64"):
                attrs[path] = [["tt.divisibility", 16]]
    return attrs


def _given(**arguments) -> dict:
    """The optional builder arguments that are set (not False or None): a
    build passes only those, so that --mono-isa also builds revisions from
    before them."""
    return {name: value for name, value in arguments.items() if value}


# The LDS bytes of the last ``_build`` (the compile metadata's ``shared``;
# Gluon's shared memory is dynamic, so the listing's fixed group segment is 0).
LAST_LDS = [0]


def _build(fn, signature, constants, options):
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constants, attrs=_attrs(fn, signature)
    )
    compiled = triton.compile(source, target=TARGET, options=options)
    assert compiled.asm["hsaco"]
    LAST_LDS[0] = compiled.metadata.shared
    return compiled.asm["amdgcn"]


def compile_attn(
    rows: int, swa_width: int, global_width: int, fused: bool = False
) -> dict[str, int]:
    """attn_kernel at ``rows``; a persistent launch must not spill. ``fused``:
    the decode-shaped variant (``attn_plan(fused=True)``) at TP4's 16 live
    heads."""
    optional = _given(live_heads=16 if fused else None, fused=fused)
    plan = k2.attn_plan(rows, HEADS, swa_width, global_width, **optional)
    signature = {
        "scratch": "*i64",
        "step": "*i32",
        "operands": ATTN_TYPES,
        **SCALARS,
        "stride_rope": "i64",
    }
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        **k2.attn_constants(rows, HEADS, swa_width, global_width, **optional),
    }
    options = {"num_warps": attn.NUM_WARPS, **extern_compile_options()}
    counts = _isa_counts(_build(k2.attn_kernel, signature, constants, options))
    # No VGPR spill and no scratch. SGPR spills go to VGPR lanes, not
    # memory; the regular main kernel spills about as many (150 at 6 rows).
    assert counts["vgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


# WoOperands' field types, in order.
WO_TYPES = ("*fp8e4nv", "*u8", "*fp8e4nv", "*u8", "*fp32", "*bf16")


def compile_wo_b(rows: int, k: int) -> dict[str, int]:
    """wo_b_kernel at ``rows`` and K ``k``: no spill of any kind, no
    scratch."""
    plan = k2.wo_b_plan(rows, k)
    signature = {"scratch": "*i64", "step": "*i32", "operands": WO_TYPES}
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        "K": k,
        "SPLITS": wo.wo_b_splits(rows, k),
    }
    options = {"num_warps": wo.NUM_WARPS, **extern_compile_options()}
    counts = _isa_counts(_build(k2.wo_b_kernel, signature, constants, options))
    assert counts["vgpr_spill_count"] == counts["sgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


# WoaOperands' field types, in order.
WOA_TYPES = ("*bf16", "*bf16", "*fp32", "*fp8e4nv", "*u8")


def compile_wo_a(rows: int, groups: int = 2) -> dict[str, int]:
    """wo_a_kernel at ``rows`` (``groups`` 2 at TP4, 4 at TP2; the padded
    attention output's row stride): no spill of any kind, no scratch."""
    plan = k2.wo_a_plan(rows, groups)
    block_k, splits = wo.wo_a_config(rows, groups)
    signature = {"scratch": "*i64", "step": "*i32", "operands": WOA_TYPES}
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        "GROUPS": groups,
        "X_ROW": HEADS * 512,
        "BLOCK_K": block_k,
        "SPLITS": splits,
    }
    options = {"num_warps": wo.NUM_WARPS, **extern_compile_options()}
    counts = _isa_counts(_build(k2.wo_a_kernel, signature, constants, options))
    assert counts["vgpr_spill_count"] == counts["sgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


def compile_attn_wo(
    rows: int,
    global_width: int,
    k: int = 2048,
    world: int = 1,
    rank: int = 0,
    ffn_seam: bool = False,
    fused_attn: bool = False,
    tp: int = 4,
    moe: bool = False,
) -> dict[str, int]:
    """attn_wo_kernel (attention -> wo_a -> wo_b in one launch, and with
    ``world`` > 1 the attention all-reduce, with ``ffn_seam`` the FFN's mHC
    seam after it, with ``moe`` the FFN's MoE after that; with
    ``fused_attn`` the decode-shaped attention variant)
    at ``rows`` and attention TP ``tp`` (TP4: 16 heads and 2 wo_a groups a
    rank; TP2: 32 and 4), wo_b K ``k``: no VGPR spill, no scratch (SGPR
    spills to VGPR lanes are allowed, as for attn_kernel)."""
    counts = attn_wo_counts(
        rows, global_width, k, world, rank, ffn_seam, fused_attn, tp, moe
    )
    assert counts["vgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


def attn_wo_counts(
    rows: int,
    global_width: int,
    k: int = 2048,
    world: int = 1,
    rank: int = 0,
    ffn_seam: bool = False,
    fused_attn: bool = False,
    tp: int = 4,
    moe: bool = False,
) -> dict[str, int]:
    """attn_wo_kernel's register, spill and scratch counts (``compile_attn_wo``'s
    build, without its asserts)."""
    groups, live_heads = 8 // tp, HEADS // tp
    if moe:  # the chained MoE at the TP's expert width
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (
            inter as expert_inter,
        )
    inter = expert_inter(tp) if moe else None
    optional = _given(ffn_seam=ffn_seam, fused_attn=fused_attn, moe=moe, inter=inter)
    # The served launch: attn_combine spreads the rank's real heads.
    plan = k2.attn_wo_plan(
        rows,
        HEADS,
        128,
        global_width,
        groups,
        k,
        world=world,
        live_heads=live_heads,
        **optional,
    )
    signature = {
        "scratch": "*i64",
        "step": "*i32",
        "operands": ATTN_TYPES,
        "woa_operands": WOA_TYPES,
        "wo_operands": WO_TYPES,
        **SCALARS,
        "stride_rope": "i64",
    }
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        **k2.attn_wo_constants(
            rows,
            HEADS,
            128,
            global_width,
            groups,
            k,
            rank,
            world,
            live_heads=live_heads,
            **optional,
        ),
    }
    if world > 1:
        signature.update({"bases": "*i64", "reduced": "*bf16"})
    else:
        constants.update({"bases": None, "reduced": None})
    if ffn_seam:
        signature["seam_table"] = "*i64"
    elif "seam_table" in k2.attn_wo_kernel.arg_names:
        constants["seam_table"] = None
    if moe:
        signature["moe_table"] = "*i64"
    elif "moe_table" in k2.attn_wo_kernel.arg_names:
        constants["moe_table"] = None
    options = {"num_warps": attn.NUM_WARPS, **extern_compile_options()}
    asm = _build(k2.attn_wo_kernel, signature, constants, options)
    return {**_isa_counts(asm), "waterfall_byte_loads": waterfall_byte_loads(asm)}


def waterfall_byte_loads(asm: str) -> int:
    """The byte loads of ``asm`` that sit in a waterfall loop (right after
    ``s_and_saveexec``): a buffer resource the compiler could not prove
    uniform, with a base it could not prove aligned, as the chained MoE's
    operand addresses were before ``k2._moe_pointer`` loaded them into
    SGPRs and stated their alignment."""
    ops = [
        line.split()[0]
        for line in asm.splitlines()
        if line.startswith("\t") and line.strip() and line.strip()[0].isalpha()
    ]
    return sum(
        prev.startswith("s_and_saveexec") and op.startswith("buffer_load_ubyte")
        for prev, op in zip(ops, ops[1:])
    )


def regular_isa(module, rows: int, global_width: int) -> tuple[str, str]:
    """AMDGCN of ``module``'s regular main and reduce kernels at a decode
    shape with inverse RoPE (``selected_attention_rope``'s launch)."""
    # The launcher's head grouping (the split count is a runtime value of
    # these kernels; written out so that --isa also builds older revisions).
    head_groups = min(4, -(-HEADS // 16))
    signature = {
        "q": "*bf16",
        "swa_cache": "*u8",
        "swa_slots": "*i32",
        "swa_lens": "*i32",
        "global_cache": "*u8",
        "global_slots": "*i32",
        "global_lens": "*i32",
        "attn_sink": "*fp32",
        "out": "*bf16",
        "part_stats": "*fp32",
        "part_acc": "*fp32",
        "part_row_sum": "*fp32",
        "part_count": "*i32",
        "part_active": "*i32",
        **SCALARS,
        "rope_positions": "*i64",
        "rope_cos_sin": "*fp32",
        "stride_rope": "i64",
    }
    constants = {
        "HAS_GLOBAL": global_width > 0,
        "HEAD_GROUPS": head_groups,
        "BLOCK_H": 16,
        "TILE_K": 64,
        "HEAD_DIM": 512,
        "ROPE_DIM": 64,
    }
    main = _build(
        module.gluon_dsv41_selected_attention_gfx950,
        signature,
        constants,
        {"num_warps": 4, "num_stages": 1},
    )
    reduce_signature = {
        "part_stats": "*fp32",
        "part_acc": "*fp32",
        "part_row_sum": "*fp32",
        "part_count": "*i32",
        "part_active": "*i32",
        "attn_sink": "*fp32",
        "out": "*bf16",
        "stride_o_t": "i64",
        "stride_o_h": "i64",
        "num_heads": "i32",
        "num_splits": "i32",
        "head_blocks": "i32",
        "rope_positions": "*i64",
        "rope_cos_sin": "*fp32",
        "stride_rope": "i64",
    }
    reduce_constants = {
        "BLOCK_H": 16,
        "HEAD_GROUPS": head_groups,
        "MAX_SPLITS": 16,
        "HEAD_DIM": 512,
        "DIM_BLOCK": 64,
        "ROPE_DIM": 64,
    }
    reduce = _build(
        module.gluon_dsv41_selected_attention_reduce_gfx950,
        reduce_signature,
        reduce_constants,
        {"num_warps": 4},
    )
    return main, reduce


def instructions(asm: str) -> list[str]:
    """The instruction lines of an AMDGCN listing (no comments, labels or
    directives), for comparing two builds of one kernel."""
    out = []
    for line in asm.splitlines():
        line = line.split(";")[0].strip()
        if line and not line.startswith(".") and not line.endswith(":"):
            out.append(line)
    return out


def mono_isa(out: Path) -> None:
    """``--mono-isa DIR``: write the instructions of the monokernel launches
    a change to shared stages (``seam.py``, ``front.py``'s GEMV, ``wo.py``,
    ``shared.py``, ``experts.py``) may reach without meaning to:
    ``seam_kernel`` and ``k1_kernel`` (``test_deepseek_v41_front_compile.py``'s
    builds), ``attn_wo_kernel`` at 4 ranks without and with the FFN seam
    (``attn_wo4seam``, the served K2) and ``shared_kernel`` at TP4
    (``test_deepseek_v41_shared_compile.py``'s build) at 1 / 6 / 48 rows, and
    ``experts_kernel`` at 4 ranks (``test_deepseek_v41_experts_compile.py``'s
    build) at 1 / 6 rows (the
    regular dispatch refuses 48). Run this file of the newer revision against
    both trees (it builds older revisions too), then ``--compare`` the two
    directories."""
    import test_deepseek_v41_experts_compile as experts_compile
    import test_deepseek_v41_front_compile as front_compile
    import test_deepseek_v41_shared_compile as shared_compile

    out.mkdir(parents=True, exist_ok=True)
    module = sys.modules[__name__]
    captured = []

    def capture(asm: str) -> dict[str, int]:
        captured.append(asm)
        return original(asm)

    original = front_compile._isa_counts
    builds = []
    for rows in (1, 6, 48):
        builds += [
            (
                f"seam-r{rows}",
                front_compile,
                lambda r=rows: front_compile.compile_seam(r),
            ),
            (f"k1-r{rows}", front_compile, lambda r=rows: front_compile.compile_k1(r)),
            (
                f"attn_wo4-r{rows}",
                module,
                lambda r=rows: compile_attn_wo(r, 512, world=4, rank=1),
            ),
            (
                f"attn_wo4seam-r{rows}",
                module,
                lambda r=rows: compile_attn_wo(r, 512, world=4, rank=1, ffn_seam=True),
            ),
            (
                f"shared-r{rows}",
                shared_compile,
                lambda r=rows: shared_compile.compile_shared(r),
            ),
        ]
        if rows in experts_compile.ROWS:
            builds.append(
                (
                    f"experts4-r{rows}",
                    experts_compile,
                    lambda r=rows: experts_compile.compile_experts(r, world=4),
                )
            )
    if os.environ.get("MONO_ISA_EXPERTS_ALL") == "1":
        # every row count of the experts compile test, at 1 and 4 ranks
        builds = [b for b in builds if not b[0].startswith("experts")]
        for world in (1, 4):
            for rows in experts_compile.ROWS:
                builds.append(
                    (
                        f"experts{world}-r{rows}",
                        experts_compile,
                        lambda r=rows, w=world: experts_compile.compile_experts(
                            r, world=w
                        ),
                    )
                )
    for name, owner, build in builds:
        owner._isa_counts = capture
        try:
            build()
        finally:
            owner._isa_counts = original
        listing = instructions(captured.pop())
        (out / f"{name}.txt").write_text("\n".join(listing) + "\n")
        print(f"{out / name}.txt {len(listing)} instructions")


def compare(base: Path, new: Path) -> bool:
    """Compare two ``--isa`` directories file by file: identical listings,
    or the vector / memory opcodes whose counts differ (register moves and
    compare encodings follow register allocation; a change of arithmetic
    shows up as an FP opcode). Returns whether every FP / MFMA / memory
    opcode count matches."""
    moves = ("v_mov_", "v_accvgpr_", "v_writelane", "v_readlane", "v_cmp_", "v_cndmask")
    ok = True
    for path in sorted(new.iterdir()):
        a = (base / path.name).read_text().splitlines()
        b = path.read_text().splitlines()
        if a == b:
            print(f"{path.name}: identical ({len(b)} instructions)")
            continue
        counts = []
        for listing in (a, b):
            c = {}
            for line in listing:
                op = line.split()[0]
                if op.startswith(("v_", "buffer_", "global_", "ds_")):
                    c[op] = c.get(op, 0) + 1
            counts.append(c)
        diff = {
            op: (counts[0].get(op, 0), counts[1].get(op, 0))
            for op in sorted(set(counts[0]) | set(counts[1]))
            if counts[0].get(op, 0) != counts[1].get(op, 0)
        }
        arithmetic = {op: v for op, v in diff.items() if not op.startswith(moves)}
        ok = ok and not arithmetic
        print(f"{path.name}: differs ({len(a)} -> {len(b)} instructions); ", end="")
        print(f"opcode count changes {diff}; non-move changes {arithmetic}")
    return ok


# (rows, swa_width, global_width): decode with a 128 window and 512 selected
# rows (10 splits up to 25 rows, 5 at 48), and an SWA-only layer (2 splits).
SHAPES = [(r, 128, g) for r in (1, 6, 8, 48) for g in (512, 0)]


@pytest.mark.parametrize(("rows", "swa_width", "global_width"), SHAPES)
def test_attn_kernel_compiles(rows, swa_width, global_width):
    compile_attn(rows, swa_width, global_width)


def test_fused_merge_block_is_the_live_groups():
    """The fused merge works in the live groups' blocks (the regular
    reduce's 64 dims), whose element order it keeps."""
    assert attn.FUSED_DB == attn.LIVE_DB == 64


def test_attn_grid_follows_the_regular_launcher():
    # selected.py's launcher: min(16, max tiles, 256 // (rows * head blocks)).
    assert [attn.grid(r, HEADS, 128, 512)[2] for r in (1, 6, 8, 25, 26, 48)] == [
        10,
        10,
        10,
        10,
        9,
        5,
    ]
    assert [attn.grid(r, HEADS, 128, 0)[2] for r in (1, 48)] == [2, 2]
    assert attn.grid(6, HEADS, 128, 512)[:2] == (4, 1)
    plan = k2.attn_plan(48, HEADS, 128, 512)
    assert [(s.name, s.tasks) for s in plan.stages] == [
        ("attn_split", 240),
        ("attn_combine", 48 * 4 * 8),
    ]


@pytest.mark.parametrize("k", [2048, 4096])
@pytest.mark.parametrize("rows", [1, 6, 8, 32, 48])
def test_wo_b_kernel_compiles(rows, k):
    compile_wo_b(rows, k)


@pytest.mark.parametrize("rows", [1, 6, 8, 16, 32, 48])
def test_wo_a_kernel_compiles(rows):
    compile_wo_a(rows)


# TP2: 32 heads, 4 wo_a groups and wo_b K 4096 a rank, the all-reduce at 2
# ranks (always one-shot), rank 1.
TP2_ROWS = [1, 6, 12, 24, 48]
TP2_K = 4096


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_wo_a_kernel_compiles_tp2(rows):
    compile_wo_a(rows, 4)


ATTN_WO_SHAPES = [(r, 512) for r in (1, 6, 8, 16, 32, 48)] + [(6, 0), (48, 0)]
# The all-reduce at TP4: one-shot below 16 rows, two-shot from 16; rank 1
# (one-shot sums its own partial first).
ATTN_WO_TP4_ROWS = [1, 6, 8, 16, 32, 48]


@pytest.mark.parametrize(("rows", "global_width"), ATTN_WO_SHAPES)
def test_attn_wo_kernel_compiles(rows, global_width):
    compile_attn_wo(rows, global_width)


@pytest.mark.parametrize("rows", ATTN_WO_TP4_ROWS)
def test_attn_wo_reduce_kernel_compiles(rows):
    compile_attn_wo(rows, 512, world=4, rank=1)


def test_attn_wo_reduce_plan():
    """At 4 ranks attn_reduce follows the partial's producer, wo_b_sum
    (unsplit wo_b too: ``wo.wo_b_row_push``), and the two-shot starts at 16
    rows (160 KiB of BF16 at 4 ranks); 2 ranks are always one-shot."""
    plan = k2.attn_wo_plan(6, HEADS, 128, 512, 2, 2048, world=4)
    names = [(s.name, s.tasks, s.reads, s.writes) for s in plan.stages][-3:]
    assert names == [
        ("wo_b", 80, ("wo_a_row",), ("wo_b_part",)),
        ("wo_b_sum", 6 * wo.SUM_BLOCKS, ("wo_b_part",), ("attn_red", "attn_red_flag")),
        ("attn_reduce", wo.RED_TASKS, ("attn_red", "attn_red_flag"), ("attn_sum",)),
    ]
    assert wo.wo_b_row_push(6, 2048, 4) and not wo.wo_b_row_push(6, 2048, 1)
    assert not wo.wo_b_row_push(48, 2048, 4)  # split: wo_b_sum anyway
    single = k2.attn_wo_plan(6, HEADS, 128, 512, 2, 2048)
    assert [s.name for s in single.stages][-1] == "wo_b"
    assert plan.world == 4 and plan.flags == ("attn_red_flag",)
    plan = k2.attn_wo_plan(48, HEADS, 128, 512, 2, 2048, world=4)
    assert [s.name for s in plan.stages][-2:] == ["wo_b_sum", "attn_reduce"]
    assert plan.stages[-2].writes == ("attn_red", "attn_red_flag")
    assert [wo.attn_reduce_two_shot(r, 4) for r in (1, 6, 8, 15, 16, 32, 48)] == [
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert not any(wo.attn_reduce_two_shot(r, 2) for r in (1, 16, 48))
    assert [wo.attn_reduce_two_shot(r, 8) for r in (9, 10)] == [False, True]


# The FFN seam after the all-reduce: one-shot and two-shot reduce, unsplit
# and split wo_b (48 rows: norm / gate row tasks fill CTAs 160-255).
ATTN_WO_SEAM_ROWS = [1, 6, 8, 16, 32, 48]


@pytest.mark.parametrize("rows", ATTN_WO_SEAM_ROWS)
def test_attn_wo_ffn_seam_kernel_compiles(rows):
    compile_attn_wo(rows, 512, world=4, rank=1, ffn_seam=True)


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_attn_wo_reduce_kernel_compiles_tp2(rows):
    compile_attn_wo(rows, 512, TP2_K, world=2, rank=1, tp=2)


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_attn_wo_ffn_seam_kernel_compiles_tp2(rows):
    """The served K2 at TP2."""
    compile_attn_wo(rows, 512, TP2_K, world=2, rank=1, ffn_seam=True, tp=2)


def test_attn_wo_plan_tp2():
    """At TP2 attn_combine merges two live 16-head groups (the rank's 32
    heads) in 64-dim tasks; wo_a is 4 groups x 1024 columns in GEMV tiles x
    the regular split; wo_b splits K 4096 four ways like the
    regular GEMM, so wo_b_sum produces the partial every rank sums; the
    reduce is one-shot; with the seam, slice folds it in. (wo_a: 4 splits
    through 32 rows, 2 at 48, the regular grouped GEMM's.)"""
    for rows in TP2_ROWS:
        plan = k2.attn_wo_plan(
            rows, HEADS, 128, 512, 4, TP2_K, world=2, live_heads=32, ffn_seam=True
        )
        stages = {s.name: s for s in plan.stages}
        assert stages["attn_combine"].tasks == rows * (2 * 8 + 2 * 4)
        assert wo.wo_a_config(rows, 4)[1] == (4 if rows <= 32 else 2)
        woa_splits = wo.wo_a_config(rows, 4)[1]
        assert (
            stages["wo_a"].tasks == 4 * 1024 // (64 if rows <= 16 else 32) * woa_splits
        )
        assert wo.wo_b_splits(rows, TP2_K) == 4
        assert stages["wo_b"].tasks == 5120 // (64 if rows <= 16 else 32) * 4
        assert stages["wo_b"].tasks <= wo.WOB_TASKS_MAX
        assert stages["wo_b_sum"].writes == ("attn_red", "attn_red_flag")
        assert "attn_reduce" not in stages and plan.world == 2
        assert not wo.attn_reduce_two_shot(rows, 2)


@pytest.mark.parametrize(("rows", "swa_width", "global_width"), SHAPES)
def test_fused_attn_kernel_compiles(rows, swa_width, global_width):
    """The decode-shaped attention variant (default off) does not spill."""
    compile_attn(rows, swa_width, global_width, fused=True)


@pytest.mark.parametrize("rows", ATTN_WO_SEAM_ROWS)
def test_fused_attn_wo_ffn_seam_kernel_compiles(rows):
    """The served launch with the variant (TOKENSPEED_DSV41_MONOKERNEL_FUSED_ATTN=1:
    TP4, in-kernel all-reduce, FFN seam) does not spill."""
    compile_attn_wo(rows, 512, world=4, rank=1, ffn_seam=True, fused_attn=True)


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_fused_attn_wo_ffn_seam_kernel_compiles_tp2(rows):
    """The served K2 at TP2 with the variant (two live 16-head groups) does
    not spill either."""
    compile_attn_wo(
        rows, 512, TP2_K, world=2, rank=1, ffn_seam=True, fused_attn=True, tp=2
    )


def test_attn_wo_ffn_seam_plan():
    """The FFN seam's slice task t is attn_reduce task t folded in: it polls
    the ranks' attn_red flags of its 32 columns itself (no attn_reduce
    stage, no attn_sum hop); norm publishes seam_in; the seam needs the
    in-kernel all-reduce."""
    for rows in (6, 48):
        plan = k2.attn_wo_plan(rows, HEADS, 128, 512, 2, 2048, world=4, ffn_seam=True)
        assert "attn_reduce" not in [s.name for s in plan.stages]
        tail = [(s.name, s.tasks, s.base, s.reads, s.writes) for s in plan.stages][-5:]
        assert tail[0][0] in ("wo_b", "wo_b_sum")
        assert tail[1:] == [
            ("slice", 160, 0, ("attn_red", "attn_red_flag"), ("seam_lin",)),
            ("norm", rows, 160, ("seam_lin",), ("seam_in",)),
            ("mix", 160, 0, ("seam_lin",), ("seam_mix",)),
            ("gate", rows, 160 + rows, ("seam_mix",), ()),
        ], tail
        assert plan.flags == ("attn_red_flag",)
    with pytest.raises(ValueError):
        k2.attn_wo_plan(6, HEADS, 128, 512, 2, 2048, world=1, ffn_seam=True)


def test_attn_wo_plan_chains_the_stages():
    """Program order attention -> wo_a -> wo_a_quant -> wo_b (-> wo_b_sum),
    each polling only earlier stages (Plan checks reads)."""
    plan = k2.attn_wo_plan(6, HEADS, 128, 512, 2, 2048)
    assert [(s.name, s.tasks, s.reads) for s in plan.stages][:2] == [
        ("attn_split", 60, ()),
        ("attn_combine", 6 * 4 * 8, ("attn_part",)),
    ]
    # 16 live heads: their group's 64-dim column tasks, then 128-dim tasks
    # of the 3 padded groups, on the CTAs past the split's.
    plan = k2.attn_wo_plan(6, HEADS, 128, 512, 2, 2048, live_heads=16)
    assert plan.stages[1].base == 60
    assert [(s.name, s.tasks, s.reads) for s in plan.stages] == [
        ("attn_split", 60, ()),
        ("attn_combine", 6 * (8 + 3 * 4), ("attn_part",)),
        ("wo_a", wo.wo_a_tasks(6, 2), ("attn_out",)),
        ("wo_a_quant", 6, ("wo_a_part",)),
        ("wo_b", wo.wo_b_tasks(6, 2048), ("wo_a_row",)),
    ]
    plan = k2.attn_wo_plan(48, HEADS, 128, 512, 2, 2048)
    assert [s.name for s in plan.stages][-2:] == ["wo_b", "wo_b_sum"]
    # The stand-alone plans still poll nothing from the host's inputs.
    assert k2.wo_a_plan(6, 2).stages[0].reads == ()
    assert k2.wo_b_plan(6, 2048).stages[0].reads == ()


# The chained MoE (attn_wo_plan(moe=True), build step 5): the served K2 at
# TP4 and TP2 with the router, route, shared expert, routed experts and the
# MoE all-reduce after its FFN seam, at the served decode / verify row
# counts.
MOE_ROWS = [1, 6, 12]


@pytest.mark.parametrize("rows", MOE_ROWS)
def test_attn_wo_moe_kernel_compiles(rows):
    """The chained K2 with the MoE does not spill VGPRs and has no scratch
    (its register table: ``python3 <this file> --moe-registers``), and its
    expert operands load as the stand-alone launch's do: no byte load in a
    waterfall loop (``waterfall_byte_loads``)."""
    counts = compile_attn_wo(rows, 512, world=4, rank=1, ffn_seam=True, moe=True)
    assert counts["waterfall_byte_loads"] == 0, counts


@pytest.mark.parametrize("rows", MOE_ROWS)
def test_attn_wo_moe_kernel_compiles_tp2(rows):
    """At TP2 (2 ranks, intermediate 1152: the shared down GEMV's exact
    tail, the routes summed one after another in the down task)."""
    counts = compile_attn_wo(
        rows, 512, TP2_K, world=2, rank=1, ffn_seam=True, tp=2, moe=True
    )
    assert counts["waterfall_byte_loads"] == 0, counts


def test_fused_attn_wo_moe_kernel_compiles():
    """With the decode-shaped attention variant too (both switches on)."""
    counts = compile_attn_wo(
        6, 512, world=4, rank=1, ffn_seam=True, fused_attn=True, moe=True
    )
    assert counts["waterfall_byte_loads"] == 0, counts


def test_moe_operand_table_needs_aligned_operands():
    """``k2.moe_operand_table`` holds the operands' addresses in order and
    refuses one that is not ``MOE_OPERAND_ALIGN_BYTES``-aligned, which the
    chained launch states of every address (``k2._moe_pointer``)."""
    import torch

    tensors = [torch.empty(64, dtype=torch.uint8) for _ in k2.MOE_OPERANDS]
    table = k2.moe_operand_table(tensors)
    assert table.tolist() == [t.data_ptr() for t in tensors]
    tensors[18] = torch.empty(64 + k2.MOE_OPERAND_ALIGN_BYTES, dtype=torch.uint8)[1:]
    with pytest.raises(ValueError, match="w13 .* not 16-byte aligned"):
        k2.moe_operand_table(tensors)


def test_attn_wo_moe_plan():
    """The MoE follows the FFN seam in program order, each stage polling
    only earlier ones: the router and ex_quant / sh_gate_up poll the seam's
    seam_in, route raises route_row for expert_ug, expert_down joins the
    shared expert's sh_out, moe_push / moe_reduce all-reduce into the MoE
    output; the router sits on the CTAs no step-4 stage uses through 7 rows;
    the MoE's peer regions sit beside the attention's. Without moe the plan
    is the step-4 K2's."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        experts,
        route,
        shared,
    )

    for rows in MOE_ROWS:
        base = k2.attn_wo_plan(
            rows, HEADS, 128, 512, 2, 2048, world=4, ffn_seam=True, live_heads=16
        )
        plan = k2.attn_wo_plan(
            rows,
            HEADS,
            128,
            512,
            2,
            2048,
            world=4,
            ffn_seam=True,
            live_heads=16,
            moe=True,
            inter=576,
        )
        assert plan.stages[: len(base.stages)] == base.stages
        moe = [(s.name, s.reads, s.writes) for s in plan.stages[len(base.stages) :]]
        assert moe == [
            ("router", ("seam_in",), ("router_part",)),
            ("route", ("router_part",), ("route_row",)),
            ("ex_quant", ("seam_in",), ("ex_q",)),
            ("sh_gate_up", ("seam_in",), ("sh_gu_part",)),
            ("sh_act", ("sh_gu_part",), ("sh_act_row",)),
            ("sh_down", ("sh_act_row",), ("sh_out",)),
            ("expert_ug", ("ex_q", "route_row"), ("ex_ug",)),
            ("expert_down", ("ex_ug", "sh_out"), ("ex_out",)),
            ("moe_push", ("ex_out",), ("moe_red", "moe_red_flag")),
            ("moe_reduce", ("moe_red", "moe_red_flag"), ("moe_sum",)),
        ], moe
        stages = {s.name: s for s in plan.stages}
        assert stages["router"].base == k2.GRID - route.TASKS
        busy = [
            (s.base + t) % k2.GRID
            for s in base.stages
            for t in range(min(s.tasks, k2.GRID))
        ]
        if rows <= 7:
            assert not set(busy) & set(range(stages["router"].base, k2.GRID))
        config = k2.moe_config(rows, 576)
        assert config["S2_BLOCK_N"] == k2.MOE_DOWN_BLOCK_N
        assert stages["expert_down"].tasks == experts.down_tasks(rows, 64)
        assert stages["expert_ug"].tasks == experts.ug_tasks(
            rows, 576, config["UG_BLOCK_N"]
        )
        assert stages["sh_gate_up"].tasks == shared.gate_up_tasks(rows, 576)
        assert plan.peers == ("attn_red", "attn_red_flag", "moe_red", "moe_red_flag")
        assert plan.flags == ("attn_red_flag", "moe_red_flag")
        constants = k2.attn_wo_constants(
            rows, HEADS, 128, 512, 2, 2048, 1, 4, True, moe=True, inter=576
        )
        assert constants["MOE"] and constants["S2_BLOCK_N"] == 64
        assert constants["SLOT_PARALLEL"] and constants["INTER"] == 576
        assert not k2.attn_wo_constants(rows, HEADS, 128, 512, 2, 2048)["MOE"]
    with pytest.raises(ValueError):  # the MoE reads the FFN seam's input
        k2.attn_wo_plan(6, HEADS, 128, 512, 2, 2048, world=4, moe=True, inter=576)
    # TP2: the same stages on 2 ranks at intermediate 1152, the down task
    # summing the routes one after another (k2.MOE_SLOT_PARALLEL_INTER).
    for rows in MOE_ROWS:
        plan = k2.attn_wo_plan(
            rows,
            HEADS,
            128,
            512,
            4,
            TP2_K,
            world=2,
            ffn_seam=True,
            live_heads=32,
            moe=True,
            inter=1152,
        )
        assert [s.name for s in plan.stages][-10:] == [n for n, _, _ in moe]
        assert plan.world == 2 and "moe_red" in plan.peers
        config = k2.moe_config(rows, 1152)
        assert not config["SLOT_PARALLEL"] and config["S2_BLOCK_N"] == 64
        assert k2.moe_config(rows, 576)["SLOT_PARALLEL"]


def moe_registers() -> None:
    """``--moe-registers``: the register table of the chained K2 with the
    MoE (TP4 at rows 1 / 6 / 12 and the built 8 / 16 / 32, TP2 at rows
    1 / 6 / 12; rank 1), beside the step-4 K2 it extends, with each build's
    LDS bytes."""
    head = "| launch | TP | rows | VGPR | SGPR | VGPR spill | SGPR spill | scratch B |"
    print(head + " LDS B |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tp, k, rows_list in ((4, 2048, MOE_ROWS + [8, 16, 32]), (2, TP2_K, MOE_ROWS)):
        for rows in rows_list:
            for name, moe in (("step-4 K2", False), ("chained K2 + MoE", True)):
                c = attn_wo_counts(
                    rows, 512, k, world=tp, rank=1, ffn_seam=True, tp=tp, moe=moe
                )
                print(
                    f"| {name} | {tp} | {rows} | {c['vgpr_count']} | "
                    f"{c['sgpr_count']} | {c['vgpr_spill_count']} | "
                    f"{c['sgpr_spill_count']} | {c['scratch_bytes']} | "
                    f"{LAST_LDS[0]} |",
                    flush=True,
                )


def moe_plan() -> None:
    """``--moe-plan``: the chained K2's MoE stages (tasks @ first CTA, polls,
    flags), its down configuration and the launch's mailbox scratch pairs,
    at TP4 and TP2, 6 and 12 rows (no compile)."""
    for tp, groups, k, width, live in ((4, 2, 2048, 576, 16), (2, 4, TP2_K, 1152, 32)):
        for rows in (6, 12):
            plan = k2.attn_wo_plan(
                rows,
                HEADS,
                128,
                512,
                groups,
                k,
                world=tp,
                ffn_seam=True,
                live_heads=live,
                moe=True,
                inter=width,
            )
            print(f"TP{tp} rows {rows}: scratch_pairs {plan.scratch_pairs}")
            print(f"  config {k2.moe_config(rows, width)}")
            for s in plan.stages:
                rounds = -(-s.tasks // plan.grid)
                print(
                    f"  {s.name} {s.tasks}@{s.base} ({rounds} rounds) "
                    f"polls {list(s.reads)} raises {list(s.writes)}"
                )


@pytest.mark.parametrize("global_width", [512, 0])
def test_regular_kernels_compile(global_width):
    for asm in regular_isa(selected, 6, global_width):
        counts = _isa_counts(asm)
        assert counts["vgpr_spill_count"] == counts["scratch_bytes"] == 0, counts


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isa":
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for rows, _, global_width in SHAPES:
            main, reduce = regular_isa(selected, rows, global_width)
            for name, asm in (("main", main), ("reduce", reduce)):
                path = out / f"{name}-r{rows}-g{global_width}.txt"
                path.write_text("\n".join(instructions(asm)) + "\n")
                print(f"{path} {len(instructions(asm))} instructions")
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        sys.exit(0 if compare(Path(sys.argv[2]), Path(sys.argv[3])) else 1)
    if len(sys.argv) == 3 and sys.argv[1] == "--mono-isa":
        mono_isa(Path(sys.argv[2]))
        sys.exit(0)
    if len(sys.argv) == 2 and sys.argv[1] == "--moe-registers":
        moe_registers()
        sys.exit(0)
    if len(sys.argv) == 2 and sys.argv[1] == "--moe-plan":
        moe_plan()
        sys.exit(0)
    test_attn_grid_follows_the_regular_launcher()
    print("attn grid ok")
    for global_width in (512, 0):
        for name, asm in zip(
            ("main", "reduce"), regular_isa(selected, 6, global_width)
        ):
            print(f"regular {name} rows=6 global={global_width} {_isa_counts(asm)}")
    for rows, swa_width, global_width in SHAPES:
        counts = compile_attn(rows, swa_width, global_width)
        print(f"attn_kernel rows={rows} global={global_width} compiled {counts}")
    for rows in (1, 6, 8, 32, 48):
        for k in (2048, 4096):
            print(f"wo_b_kernel rows={rows} k={k} compiled {compile_wo_b(rows, k)}")
    for rows in (1, 6, 8, 16, 32, 48):
        print(f"wo_a_kernel rows={rows} compiled {compile_wo_a(rows)}")
    test_attn_wo_plan_chains_the_stages()
    print("attn_wo plan ok")
    for rows, global_width in ATTN_WO_SHAPES:
        counts = compile_attn_wo(rows, global_width)
        print(f"attn_wo_kernel rows={rows} global={global_width} compiled {counts}")
    test_attn_wo_reduce_plan()
    print("attn_wo reduce plan ok")
    for rows in ATTN_WO_TP4_ROWS:
        counts = compile_attn_wo(rows, 512, world=4, rank=1)
        print(f"attn_wo_kernel world=4 rank=1 rows={rows} compiled {counts}")
    test_attn_wo_ffn_seam_plan()
    print("attn_wo ffn seam plan ok")
    for rows in ATTN_WO_SEAM_ROWS:
        counts = compile_attn_wo(rows, 512, world=4, rank=1, ffn_seam=True)
        print(f"attn_wo_kernel world=4 rank=1 ffn_seam rows={rows} compiled {counts}")
    test_attn_wo_plan_tp2()
    print("attn_wo TP2 plan ok")
    for rows in TP2_ROWS:
        print(f"wo_a_kernel TP2 rows={rows} compiled {compile_wo_a(rows, 4)}")
        counts = compile_attn_wo(rows, 512, TP2_K, world=2, rank=1, ffn_seam=True, tp=2)
        print(f"attn_wo_kernel world=2 rank=1 ffn_seam rows={rows} compiled {counts}")
