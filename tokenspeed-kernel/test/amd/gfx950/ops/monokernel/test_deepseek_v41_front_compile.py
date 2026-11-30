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

"""Compile the DeepSeek V4.1 K1 launches (``deepseek_v41/k1.py``: the seam
alone, the front alone and the seam + front) for gfx950 without an AMD GPU,
at the row counts and head counts the GPU tests run, and check their plans
and that none spills. Imports only ``tokenspeed_kernel_amd`` (the kernels'
own modules), so it also runs as a plain script on a host whose GPUs are
busy (``python3 <this file>``)."""

from __future__ import annotations

import re

import pytest
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import front, k1

TARGET = triton.backends.compiler.GPUTarget("hip", "gfx950", 64)

# FrontOperands' field types, in order.
FRONT_TYPES = (
    "*fp8e4nv",  # codes
    "*u8",  # scales
    "*fp8e4nv",  # wqkv
    "*u8",  # wqkv_scales
    "*fp32",  # partial
    "*bf16",  # q_norm_weight
    "*bf16",  # qr
    "*fp8e4nv",  # q_codes
    "*u8",  # q_scales
    "*bf16",  # kv_norm_weight
    "*i64",  # positions
    "*fp32",  # cos_sin
    "*u8",  # cache
    "*i64",  # slots
    "*fp8e4nv",  # wq_b
    "*u8",  # wq_b_scales
    "*bf16",  # q_out
)
# SeamOperands' field types, in order.
SEAM_TYPES = (
    *("*bf16", "*bf16", "*fp32", "*fp32", "*fp32", "*bf16", "*bf16", "*bf16"),
    *("*bf16", "*fp8e4nv", "*u8", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32"),
    *("*fp32", "*fp32", "*fp32"),
)


def _isa_counts(asm: str) -> dict[str, int]:
    """The kernel's register, spill and scratch counts from its AMDGCN."""
    keys = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count")
    counts = {k: int(re.search(rf"\.{k}:\s+(\d+)", asm).group(1)) for k in keys}
    scratch = re.search(r"\.private_segment_fixed_size:\s+(\d+)", asm)
    counts["scratch_bytes"] = int(scratch.group(1))
    return counts


def _compile(fn, signature, constants):
    """Compile for gfx950; a persistent launch must not spill to scratch."""
    source = gluon._runtime.GluonASTSource(fn, signature, constexprs=constants)
    options = {"num_warps": front.NUM_WARPS, **extern_compile_options()}
    compiled = triton.compile(source, target=TARGET, options=options)
    assert compiled.asm["hsaco"]
    counts = _isa_counts(compiled.asm["amdgcn"])
    assert counts["vgpr_spill_count"] == counts["sgpr_spill_count"] == 0, counts
    assert counts["scratch_bytes"] == 0, counts
    return counts


def compile_front(rows: int, heads: int) -> dict[str, int]:
    plan = k1.front_plan(rows, heads)
    signature = {
        "scratch": "*i64",
        "step": "*i32",
        "operands": FRONT_TYPES,
        "num_pages": "i32",
        "swa_page_stride": "i64",
    }
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        "Q_EPS": 1e-20,
        "KV_EPS": 1e-20,
        "SPLITS": front.qkv_splits(rows),
        "HP": k1.HEADS_PADDED,
    }
    return _compile(k1.front_kernel, signature, constants)


def compile_seam(rows: int) -> dict[str, int]:
    plan = k1.seam_plan(rows)
    signature = {"scratch": "*i64", "step": "*i32", "operands": SEAM_TYPES}
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        "EPS": 1e-20,
        "QUANT": True,
        "HC_EPS": 1e-6,
        "SINKHORN_ITERS": 20,
    }
    return _compile(k1.seam_kernel, signature, constants)


def compile_k1(rows: int, heads: int = 16) -> dict[str, int]:
    """k1_kernel at ``rows`` for a rank of ``heads`` query heads (16 at TP4,
    32 at TP2)."""
    plan = k1.k1_plan(rows, heads)
    signature = {
        "scratch": "*i64",
        "step": "*i32",
        "seam_operands": SEAM_TYPES,
        "operands": FRONT_TYPES,
        "num_pages": "i32",
        "swa_page_stride": "i64",
    }
    constants = {
        "trace_buf": None,
        "PLAN": plan.key,
        "EPS": 1e-20,
        "HC_EPS": 1e-6,
        "SINKHORN_ITERS": 20,
        "SPLITS": front.qkv_splits(rows),
        "HP": k1.HEADS_PADDED,
    }
    return _compile(k1.k1_kernel, signature, constants)


@pytest.mark.parametrize("heads", [16, 32])
@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_front_kernel_compiles(rows, heads):
    compile_front(rows, heads)


@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_seam_kernel_compiles(rows):
    compile_seam(rows)


@pytest.mark.parametrize("rows", [1, 6, 8, 48])
def test_k1_kernel_compiles(rows):
    compile_k1(rows)


# TP2: 32 heads a rank (wq_b 256 tasks up to 16 rows, 512 above).
TP2_ROWS = [1, 6, 12, 24, 48]


@pytest.mark.parametrize("rows", TP2_ROWS)
def test_k1_kernel_compiles_tp2(rows):
    compile_k1(rows, 32)


def test_qkv_splits_follow_the_regular_gemm():
    # gemm/mxfp8/decode.py's tuned (1792, 5120) table: 5 splits up to 32
    # rows, 4 at 33-64; wq_b (8192 or 16384 x 1280) never splits.
    assert [front.qkv_splits(r) for r in (1, 6, 8, 16, 17, 32)] == [5] * 6
    assert [front.qkv_splits(r) for r in (33, 48)] == [4, 4]
    assert all(front.wqb_splits(r, h) == 1 for r in (1, 6, 48) for h in (8, 16, 32))


if __name__ == "__main__":
    test_qkv_splits_follow_the_regular_gemm()
    print("qkv_splits ok")
    for rows in (1, 6, 8, 48):
        print(f"seam_kernel rows={rows} compiled {compile_seam(rows)}")
        for heads in (16, 32):
            counts = compile_front(rows, heads)
            print(f"front_kernel rows={rows} heads={heads} compiled {counts}")
        counts = compile_k1(rows)
        print(f"k1_kernel rows={rows} compiled {counts}")
    for rows in TP2_ROWS:
        print(f"k1_kernel TP2 rows={rows} compiled {compile_k1(rows, 32)}")
