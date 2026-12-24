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

"""In-register DeepSeek V4.1 interleaved RoPE helpers for GFX950 kernels.

``rope_tail_cos_sin`` and ``rope_tail_rotate`` rotate the RoPE tail of BF16
tiles in registers, inside a kernel that already holds them (the eight-wave
selected attention's query prologue, the E4M3 prefill attention's prologue
and epilogue): FP32 products as unpacked ``v_mul_f32`` (no contraction
whatever the caller's FP fusion), then the sum, then one BF16 rounding, the
arithmetic of an in-place RoPE launch.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon

__all__ = [
    "rope_tail_bf16",
    "rope_tail_cos_sin",
    "rope_tail_rotate",
]


# One FP32 product as an unpacked VOP3 op: inline assembly LLVM cannot contract
# into an FMA with the add that follows it, whatever the caller kernel's
# enable_fp_fusion is.
@gluon.jit
def _product(a, b):
    return gl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=gl.float32, is_pure=True,
        pack=1,
    )  # fmt: skip


@gluon.jit
def rope_tail_cos_sin(
    table_row,
    live,
    ROWS: gl.constexpr,
    C: gl.constexpr,
    LAYOUT: gl.constexpr,
    DIM_BASE: gl.constexpr,
    ROPE_DIM: gl.constexpr,
):
    """The cosine and sine ``rope_tail_rotate`` takes for BF16 tiles [ROWS, C]
    in LAYOUT whose columns are head dims DIM_BASE .. DIM_BASE + C of a
    512-dim head: one per (even, odd) column pair, in the pairs' layout, the
    last ROPE_DIM of the 512 dims from the FP32 table row ``table_row``
    (cosine ``table_row[j]``, sine ``table_row[ROPE_DIM // 2 + j]`` of pair
    j), 1 and 0 for the others; with ``live`` false (a row with no work) all
    1 and 0, loading nothing. Load them early to hide their latency."""
    shape = gl.zeros([ROWS, C], gl.bfloat16, LAYOUT)
    even, _ = gl.split(gl.reshape(shape, [ROWS, C // 2, 2]))
    pair_layout: gl.constexpr = gl.SliceLayout(0, even.type.layout)
    FIRST: gl.constexpr = (512 - ROPE_DIM - DIM_BASE) // 2
    pair = gl.arange(0, C // 2, layout=pair_layout)
    rope = pair >= FIRST
    # Every pair reads a table entry (pair mod ROPE_DIM / 2: a thread's
    # consecutive pairs read consecutive entries, one vector load), and the
    # pairs outside the tail take 1 and 0 after the load.
    j = pair % (ROPE_DIM // 2)
    cosine = gl.load(table_row + j, mask=live, other=1.0)
    sine = gl.load(table_row + ROPE_DIM // 2 + j, mask=live, other=0.0)
    return gl.where(rope, cosine, 1.0), gl.where(rope, sine, 0.0)


@gluon.jit
def rope_tail_rotate(
    x,
    cosine,
    sine,
    DIM_BASE: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    INVERSE: gl.constexpr = False,
):
    """Rotate the interleaved RoPE tail of BF16 tiles ``x`` [rows, C] in
    registers, with the arithmetic ``dsv41.rope_inplace`` applies in memory,
    by ``rope_tail_cos_sin``'s pairs of the same tile shape and layout
    (every row of ``x`` shares one position).

    As the in-place launch: FP32 products rounded one by one, then the sum,
    then one BF16 rounding; columns outside the tail are returned unchanged.
    The products are inline assembly, so a caller kernel may enable FP fusion.
    INVERSE rotates back by the table's negated sines: the bits the in-place
    launch gives with the inverse table [cos, -sin] (negation commutes with
    rounding, and a - (-b) is a + b in IEEE arithmetic).
    """
    ROWS: gl.constexpr = x.shape[0]
    C: gl.constexpr = x.shape[1]
    FIRST: gl.constexpr = (512 - ROPE_DIM - DIM_BASE) // 2
    even, odd = gl.split(gl.reshape(x, [ROWS, C // 2, 2]))
    pair = gl.arange(0, C // 2, layout=gl.SliceLayout(0, even.type.layout))
    e = even.to(gl.float32)
    o = odd.to(gl.float32)
    cos2 = gl.broadcast(gl.convert_layout(cosine, pair.type.layout)[None, :], e)[0]
    sin2 = gl.broadcast(gl.convert_layout(sine, pair.type.layout)[None, :], e)[0]
    if INVERSE:
        out_even = (_product(e, cos2) + _product(o, sin2)).to(x.dtype)
        out_odd = (_product(o, cos2) - _product(e, sin2)).to(x.dtype)
    else:
        out_even = (_product(e, cos2) - _product(o, sin2)).to(x.dtype)
        out_odd = (_product(o, cos2) + _product(e, sin2)).to(x.dtype)
    keep = gl.broadcast((pair >= FIRST)[None, :], e)[0]
    out_even = gl.where(keep, out_even, even)
    out_odd = gl.where(keep, out_odd, odd)
    return gl.convert_layout(
        gl.reshape(gl.join(out_even, out_odd), [ROWS, C]), x.type.layout
    )


@gluon.jit
def rope_tail_bf16(x, table_row, DIM_BASE: gl.constexpr, ROPE_DIM: gl.constexpr):
    """``rope_tail_rotate`` of ``x`` by ``table_row``, loaded here."""
    cosine, sine = rope_tail_cos_sin(
        table_row, True, x.shape[0], x.shape[1], x.type.layout, DIM_BASE, ROPE_DIM
    )
    return rope_tail_rotate(x, cosine, sine, DIM_BASE, ROPE_DIM)
