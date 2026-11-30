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
"""Compile K2's shared-expert launch (``deepseek_v41/k2.py``
``shared_kernel``: ``shared.py``'s ``sh_gate_up``, ``sh_act`` and
``sh_down``) for gfx950 without an AMD GPU, at the row counts the GPU test
runs, and check its plan, its split / tail choices against the regular
decode GEMM's configuration, and that it does not spill. Imports only
``tokenspeed_kernel_amd``, so it also runs as a plain script."""

from __future__ import annotations

import pytest
from test_deepseek_v41_attn_compile import _build
from test_deepseek_v41_front_compile import _isa_counts
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _choose_config
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2, shared
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import inter

# SharedOperands' field types, in order.
SHARED_TYPES = (
    *("*fp8e4nv", "*u8", "*fp8e4nv", "*u8", "*fp32"),
    *("*fp8e4nv", "*u8", "*fp8e4nv", "*u8", "*bf16"),
)
ROWS = [1, 6, 8, 16, 32, 48]
INTER = inter(4)  # TP4: 576


def compile_shared(rows: int, inter: int = INTER) -> dict[str, int]:
    """shared_kernel at ``rows``: no spill of any kind, no scratch."""
    plan = k2.shared_plan(rows, inter)
    signature = {"scratch": "*i64", "step": "*i32", "operands": SHARED_TYPES}
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        **k2.shared_constants(rows, inter),
    }
    options = {"num_warps": shared.NUM_WARPS, **extern_compile_options()}
    counts = _isa_counts(_build(k2.shared_kernel, signature, constants, options))
    assert counts["vgpr_spill_count"] == counts["sgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


@pytest.mark.parametrize("rows", ROWS)
def test_shared_kernel_compiles(rows):
    compile_shared(rows)


def test_shared_plan_follows_the_regular_gemms():
    """At TP4 the regular gate/up GEMM splits K 5 ways (32 groups a split)
    and the down GEMM is unsplit with a K tail (576 = 2 x 256 + 64, or
    4 x 128 + 64 at 48 rows), so sh_down runs the GEMV's TAIL mode."""
    for rows in ROWS:
        config = _choose_config(rows, 2 * INTER, 5120)
        assert shared.gate_up_splits(rows, INTER) == config[6] == 5
        down = _choose_config(rows, 5120, INTER)
        assert down[6] == 1 and INTER % down[2] != 0
        assert shared.down_tail(rows, INTER)
        plan = k2.shared_plan(rows, INTER)
        tile = 64 if rows <= 16 else 32
        assert [(s.name, s.tasks, s.base, s.reads, s.writes) for s in plan.stages] == [
            ("sh_gate_up", 2 * INTER // tile * 5, 0, (), ("sh_gu_part",)),
            ("sh_act", rows, 160, ("sh_gu_part",), ("sh_act_row",)),
            ("sh_down", 5120 // tile, 0, ("sh_act_row",), ("sh_out",)),
        ]
    # The chained form polls the FFN seam's published input.
    stages = shared.stages(
        {"sh_gate_up": 0, "sh_act": 160, "sh_down": 0}, 6, INTER, wait=True
    )
    assert stages[0].reads == ("seam_in",)
    # TP8's gate/up split (8 over 160 groups) is not whole GEMV chunks:
    # refused.
    with pytest.raises(ValueError):
        shared.gate_up_splits(6, inter(8))


TP2_ROWS = [1, 6, 12]


def test_shared_plan_at_tp2_takes_the_exact_tail():
    """At TP2 (intermediate 1152 a rank) the regular gate/up GEMM splits K
    5 ways (whole GEMV chunks) and the down GEMM's BLOCK_K 128 divides K
    1152 (36 groups: 4 GEMV chunks and 4 groups), so it runs no K-tail tile:
    sh_down's GEMV takes the exact tail (front.EXACT_TAIL: the groups past K
    add nothing)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front

    for rows in TP2_ROWS:
        assert shared.gate_up_splits(rows, inter(2)) == 5
        down = _choose_config(rows, 5120, inter(2))
        assert down[6] == 1 and inter(2) % down[2] == 0
        assert shared.down_tail(rows, inter(2)) == int(front.EXACT_TAIL) == 2
        assert shared.down_tail(rows, INTER) is True


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_shared_kernel_compiles_tp2(rows):
    compile_shared(rows, inter(2))


if __name__ == "__main__":
    test_shared_plan_follows_the_regular_gemms()
    print("shared plan ok")
    for rows in ROWS:
        print(f"shared_kernel rows={rows} compiled {compile_shared(rows)}")
    test_shared_plan_at_tp2_takes_the_exact_tail()
    for rows in TP2_ROWS:
        counts = compile_shared(rows, inter(2))
        print(f"shared_kernel TP2 rows={rows} compiled {counts}")
