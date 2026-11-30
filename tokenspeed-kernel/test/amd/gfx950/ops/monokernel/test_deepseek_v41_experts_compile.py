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
"""Compile K2's routed-expert launch (``deepseek_v41/k2.py``
``experts_kernel``: ``experts.py``'s ``ex_quant``, ``expert_ug`` and
``expert_down``) for gfx950 without an AMD GPU at the GPU test's row counts,
check its plan against the regular dispatch and that it does not spill.
``--isa DIR`` writes the regular stage-1 / stage-2 kernels' instructions as
TokenSpeed's dispatch specializes them at TP4 (compare a base and a new
revision with ``test_deepseek_v41_attn_compile.py --compare``).
``--spill-probe '<JSON>' <world> <rows>...`` prints experts_kernel's
register, spill and scratch counts with ``k2.experts_constants`` entries
replaced (a probe of a tile or hint before it is adopted). Imports only
``tokenspeed_kernel_amd``, so it also runs as a plain script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from test_deepseek_v41_attn_compile import _build, instructions
from test_deepseek_v41_front_compile import _isa_counts
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import decode_stage1, decode_stage2

if __name__ == "__main__" and sys.argv[1:2] == ["--isa"]:
    k2 = experts = None  # --isa builds only the regular kernels (any revision)
else:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        experts,
        k2,
    )

# ExpertOperands' field types, in order (strides: an int32 table).
EXPERT_TYPES = (
    *("*bf16", "*u8", "*u8", "*u8", "*u8", "*i32", "*fp32"),
    *("*u8", "*u8", "*u8", "*u8", "*bf16", "*bf16"),
)
ROWS = [1, 2, 6, 8, 16, 32]
INTER = 576  # TP4: dims.inter(4)


def experts_counts(
    rows: int,
    join: bool = True,
    world: int = 1,
    overrides: dict | None = None,
    inter: int = INTER,
) -> dict[str, int]:
    """experts_kernel's register, spill and scratch counts at ``rows``
    (``world`` > 1: with the MoE all-reduce, rank 1) and a rank's expert
    intermediate width ``inter`` (TP4's by default), ``overrides``
    replacing ``k2.experts_constants`` entries (``S2_BLOCK_N`` /
    ``UG_BLOCK_N`` also set the plan's tiles)."""
    overrides = overrides or {}
    plan = k2.experts_plan(
        rows,
        inter,
        world,
        block_n=overrides.get("S2_BLOCK_N"),
        ug_block_n=overrides.get("UG_BLOCK_N"),
    )
    signature = {
        "scratch": "*i64",
        "step": "*i32",
        "operands": EXPERT_TYPES,
        "strides": "*i32",
        "bases": "*i64",
        "reduced": "*bf16",
    }
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        **k2.experts_constants(
            rows, inter, join=join, rank=1 if world > 1 else 0, world=world
        ),
        **overrides,
    }
    if world == 1:
        signature.pop("bases")
        signature.pop("reduced")
        constants.update(bases=None, reduced=None)
    options = {"num_warps": experts.NUM_WARPS, **extern_compile_options()}
    return _isa_counts(_build(k2.experts_kernel, signature, constants, options))


def compile_experts(
    rows: int, join: bool = True, world: int = 1, inter: int = INTER
) -> dict[str, int]:
    """experts_kernel at ``rows`` (``world`` > 1: with the MoE all-reduce,
    rank 1) and intermediate width ``inter``: no spill of any kind, no
    scratch."""
    counts = experts_counts(rows, join, world, inter=inter)
    assert counts["vgpr_spill_count"] == counts["sgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


def regular_isa(rows: int) -> tuple[str, str]:
    """The regular direct stage 1 (BLOCK_N 64, quantized output, 4 waves) and
    finalized stage 2 (1 wave) as ``fused/moe.py`` launches them at TP4 for
    ``rows`` (SwiGLU alpha 1, limit 10, beta 0; runtime strides i32)."""
    s1 = decode_stage1._stage1_mxfp4_direct_mfma_gluon
    names = s1.arg_names
    pointers = ("*u8", "*u8", "*u8", "*u8", "*i32", "*u8", "*u8")
    signature = dict(zip(names[:7], pointers))
    signature.update({n: "i32" for n in names[7:27] if n != "N_PHYS"})
    constants = {
        "N_PHYS": 2 * INTER,
        "K_PACKED": 2560,
        "TOPK": 6,
        "BLOCK_K": 128,
        "BLOCK_N": 64,
        "M_DUP": 4,
        "QUANTIZE_OUTPUT": True,
        "SWIGLU_ALPHA": 1.0,
        "SWIGLU_LIMIT": 10.0,
        "SWIGLU_BETA": 0.0,
        "PREFETCH_TILES": 0,
        # TP4's W13 (384 x 2560 x 1152 bytes) stays below 2**31.
        "W_EXPERT_IN_BASE": False,
        "stride_xk": 1,
        "stride_on": 1,
        "stride_tis": 1,
    }
    for name in ("stride_xk", "stride_on", "stride_tis"):
        signature.pop(name)
    one = _build(s1, signature, constants, {"num_warps": 4})
    s2 = decode_stage2._stage2_mxfp4_direct_mfma_gluon
    names = s2.arg_names
    pointers = ("*u8", "*u8", "*u8", "*u8", "*i32", "*fp32", "*bf16", "*i32")
    signature = dict(zip(names[:8], pointers))
    signature.update({n: "i32" for n in names[8:28] if n != "N_PHYS"})
    slot_parallel = rows <= 32
    constants = {
        "N_PHYS": 5120,
        "I_PACKED": INTER // 2,
        "TOPK": 6,
        "BLOCK_K": 128,
        "BLOCK_N": (32 if rows >= 12 else 16) if slot_parallel else 16,
        "M_DUP": 4,
        "PIPELINE_K": True,
        "DEFER_FINALIZE": False,
        "SLOT_PARALLEL": slot_parallel,
        "stride_ik": 1,
        "stride_on": 1,
        "stride_tis": 1,
        "stride_tws": 1,
    }
    for name in ("stride_ik", "stride_on", "stride_tis", "stride_tws"):
        signature.pop(name)
    two = _build(s2, signature, constants, {"num_warps": 1})
    return one, two


@pytest.mark.parametrize("rows", ROWS)
def test_experts_kernel_compiles(rows):
    compile_experts(rows)


@pytest.mark.parametrize("rows", ROWS)
def test_experts_all_reduce_compiles(rows):
    """4 ranks: one-shot order below 16 rows, two-shot from 16."""
    compile_experts(rows, world=4)


# TP2: MoE TP2 (1152 intermediate columns a rank), the MoE all-reduce at 2
# ranks (always one-shot). The regular slot-parallel direct decode serves
# this shape through 12 rows only (fused/moe.py
# _SLOT_PARALLEL_DIRECT_DECODE_MAX_M), so the stages refuse 24 and 48.
TP2_INTER = 1152  # TP2: dims.inter(2)
TP2_ROWS = [1, 6, 12]


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_experts_all_reduce_compiles_tp2(rows):
    compile_experts(rows, world=2, inter=TP2_INTER)


def test_experts_tp2_follows_the_regular_dispatch():
    for rows in TP2_ROWS:
        assert experts.regular_config(rows, TP2_INTER)["SLOT_PARALLEL"]
    for rows in (13, 24, 48):
        with pytest.raises(ValueError):
            experts.regular_config(rows, TP2_INTER)
    plan = k2.experts_plan(6, TP2_INTER, 2)
    assert [(s.name, s.tasks, s.base) for s in plan.stages[3:]] == [
        ("moe_push", 6, 160),
        ("moe_reduce", 160, 0),
    ]
    assert plan.world == 2
    assert not any(
        k2.experts_constants(r, TP2_INTER, world=2)["TWO_SHOT"] for r in TP2_ROWS
    )


def test_expert_ug_takes_the_w13_offset_in_base_at_tp2():
    """The regular launch's W_EXPERT_IN_BASE choice (``num_local_experts x
    w1.stride(0) > 2**31``, ``decode_stage1``) at the unpadded W13 sizes:
    TP2's 384 x 2560 x 2304 bytes end past 2**31, TP4's and TP8's do not."""
    assert experts.w13_expert_in_base(TP2_INTER)
    assert not experts.w13_expert_in_base(INTER)
    assert not experts.w13_expert_in_base(320)


def test_experts_kernel_compiles_without_join():
    compile_experts(6, join=False)


@pytest.mark.parametrize("rows", [6, 16])
def test_regular_stages_compile(rows):
    for asm in regular_isa(rows):
        counts = _isa_counts(asm)
        assert counts["scratch_bytes"] == 0, counts


def test_experts_plan_follows_the_regular_dispatch():
    """Stage 1: a task a route and 64-column slice (18 at TP4), 128 columns
    (9) from 8 rows; stage 2: the regular slot-parallel schedule through 32
    rows (the regular tiles: 16 columns below 12 rows, 32 from 12), which
    the launch runs on 128-column down tasks with stage 1 prefetching 4
    tiles (``experts.stage_config``). At 48 rows the regular dispatch leaves
    the direct family: refused."""
    expected = {1: 16, 2: 16, 6: 16, 8: 16, 16: 32, 32: 32}
    for rows in ROWS:
        config = experts.regular_config(rows, INTER)
        assert config["SLOT_PARALLEL"]
        assert config["S2_BLOCK_N"] == expected[rows]
        assert config["S2_BLOCK_K"] == 128 and config["PREFETCH"] == 0
        launch = experts.stage_config(rows, INTER)
        ug = 128 if rows >= 8 else 64
        assert launch == {**config, "S2_BLOCK_N": 128, "PREFETCH": 4, "UG_BLOCK_N": ug}
        assert {
            k: v for k, v in k2.experts_constants(rows, INTER).items() if k in launch
        } == launch
        plan = k2.experts_plan(rows, INTER)
        assert [(s.name, s.tasks, s.reads, s.writes) for s in plan.stages] == [
            ("ex_quant", rows, (), ("ex_q",)),
            ("expert_ug", rows * 6 * (2 * INTER // ug), ("ex_q",), ("ex_ug",)),
            ("expert_down", rows * 5120 // 128, ("ex_ug",), ("ex_out",)),
        ]
    for rows in (33, 48):
        with pytest.raises(ValueError):
            experts.regular_config(rows, INTER)
    # The MoE all-reduce: a push task a row on 160.., 160 reduce tasks.
    plan = k2.experts_plan(6, INTER, 4)
    assert [(s.name, s.tasks, s.base) for s in plan.stages[3:]] == [
        ("moe_push", 6, 160),
        ("moe_reduce", 160, 0),
    ]
    assert plan.peers == ("moe_red", "moe_red_flag")
    assert k2.experts_constants(16, INTER, world=4)["TWO_SHOT"]
    assert not k2.experts_constants(8, INTER, world=4)["TWO_SHOT"]


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--spill-probe":
        # --spill-probe '<JSON overrides>' <world> <rows>...: a compile-only
        # probe of experts_kernel's counts with experts_constants entries
        # replaced (e.g. '{"ALIGN_W2_STRIDE": false, "PREFETCH": 8}'), one
        # JSON line a row count; "spill_free" as compile_experts requires.
        overrides, world = json.loads(sys.argv[2]), int(sys.argv[3])
        for rows in map(int, sys.argv[4:]):
            counts = experts_counts(rows, world=world, overrides=overrides)
            spill_free = (
                counts["vgpr_spill_count"]
                == counts["sgpr_spill_count"]
                == counts["scratch_bytes"]
                == 0
            )
            print(
                json.dumps(
                    {
                        "overrides": overrides,
                        "world": world,
                        "rows": rows,
                        "spill_free": spill_free,
                        **counts,
                    }
                ),
                flush=True,
            )
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == "--isa":
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for rows in (6, 16, 48):  # 48: the plain (not slot-parallel) tiles
            for name, asm in zip(("stage1", "stage2"), regular_isa(rows)):
                path = out / f"{name}-r{rows}.txt"
                path.write_text("\n".join(instructions(asm)) + "\n")
                print(f"{path} {len(instructions(asm))} instructions")
        sys.exit(0)
    test_experts_plan_follows_the_regular_dispatch()
    print("experts plan ok")
    for rows in ROWS:
        print(f"experts_kernel rows={rows} compiled {compile_experts(rows)}")
        print(f"  world 4: {compile_experts(rows, world=4)}")
