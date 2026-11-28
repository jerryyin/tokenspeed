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
"""Compile K2's MoE gate launch (``deepseek_v41/k2.py`` ``router_kernel``:
``route.py``'s ``router`` and ``route``) for gfx950 without an AMD GPU, at
the row counts and routing modes the GPU test runs, and check its plan and
that it does not spill. ``--isa DIR`` writes the regular
``gluon_sqrt_softplus_topk_gfx950``'s AMDGCN for each routing mode (used to
show that moving its body into ``sqrt_softplus_topk_program`` left its
instructions unchanged; compare two such directories with
``test_deepseek_v41_attn_compile.py --compare``). Imports only
``tokenspeed_kernel_amd``, so it also runs as a plain script."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from test_deepseek_v41_attn_compile import _build, instructions
from test_deepseek_v41_front_compile import _isa_counts
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd.ops.gfx950.moe import sqrt_softplus_topk as topk

if __name__ == "__main__" and sys.argv[1:2] == ["--isa"]:
    k2 = route = None  # --isa builds only the regular top-k kernel (any revision)
else:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import k2, route

# RouterOperands' field types, in order.
ROUTER_TYPES = ("*bf16", "*bf16", "*fp32", "*fp32", "*i32", "*i32", "*fp32", "*i32")
# (HAS_BIAS, HASH_ROUTING): the model's bias-routed layers and hash-routed ones.
MODES = [(True, False), (False, True)]
ROWS = [1, 6, 8, 16, 32, 48]


def compile_router(rows: int, has_bias: bool, hash_routing: bool) -> dict[str, int]:
    """router_kernel at ``rows``: no spill of any kind, no scratch."""
    plan = k2.router_plan(rows)
    signature = {"scratch": "*i64", "step": "*i32", "operands": ROUTER_TYPES}
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        "HAS_BIAS": has_bias,
        "HASH_ROUTING": hash_routing,
        "RENORMALIZE": True,
        "SCALE": 1.5,
    }
    options = {"num_warps": route.NUM_WARPS, **extern_compile_options()}
    counts = _isa_counts(_build(k2.router_kernel, signature, constants, options))
    assert counts["vgpr_spill_count"] == counts["sgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


def regular_topk_isa(has_bias: bool, hash_routing: bool, split: int) -> str:
    """The regular top-k kernel as its launcher specializes it for V4.1
    decode (384 experts, top-6, renormalized, x 1.5, no scores, ``split``
    router partials)."""
    fn = topk.gluon_sqrt_softplus_topk_gfx950
    pointers = ("*fp32", "*fp32", "*i32", "*i32", "*fp32", "*i32", "*fp32")
    names = fn.arg_names
    signature = dict(zip(names[:7], pointers))
    signature.update({name: "i32" for name in names[7:19]})
    constants = {
        "E": 384,
        "EP": 512,
        "TOPK": 6,
        "TKP": 8,
        "HAS_BIAS": has_bias,
        "HASH_ROUTING": hash_routing,
        "RENORMALIZE": True,
        "NEED_SCORES": False,
        "SCALE": 1.5,
        "SPLIT": split,
        # Unit strides specialize to constants at launch.
        "stride_le": 1,
        "stride_be": 1,
        "stride_hk": 1,
        "stride_wk": 1,
        "stride_ik": 1,
        "stride_se": 1,
    }
    for name in [n for n in constants if n.startswith("stride_")]:
        signature.pop(name)
    return _build(fn, signature, constants, {"num_warps": 1})


def test_router_plan():
    plan = k2.router_plan(6)
    assert [(s.name, s.tasks) for s in plan.stages] == [("router", 60), ("route", 6)]
    assert route.SPLITS == 10 and route.TASKS == 60


@pytest.mark.parametrize(("has_bias", "hash_routing"), MODES)
@pytest.mark.parametrize("rows", ROWS)
def test_router_kernel_compiles(rows, has_bias, hash_routing):
    compile_router(rows, has_bias, hash_routing)


@pytest.mark.parametrize(("has_bias", "hash_routing"), MODES)
def test_regular_topk_compiles(has_bias, hash_routing):
    counts = _isa_counts(regular_topk_isa(has_bias, hash_routing, 10))
    assert counts["vgpr_spill_count"] == counts["scratch_bytes"] == 0, counts


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isa":
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for has_bias, hash_routing in MODES:
            for split in (1, 10):
                asm = regular_topk_isa(has_bias, hash_routing, split)
                path = (
                    out
                    / f"topk-bias{int(has_bias)}-hash{int(hash_routing)}-s{split}.txt"
                )
                path.write_text("\n".join(instructions(asm)) + "\n")
                print(f"{path} {len(instructions(asm))} instructions")
        sys.exit(0)
    test_router_plan()
    print("router plan ok")
    for has_bias, hash_routing in MODES:
        print(f"regular topk bias={has_bias} hash={hash_routing}", end=" ")
        print(_isa_counts(regular_topk_isa(has_bias, hash_routing, 10)))
        for rows in ROWS:
            counts = compile_router(rows, has_bias, hash_routing)
            print(
                f"router_kernel rows={rows} bias={has_bias} hash={hash_routing} {counts}"
            )
