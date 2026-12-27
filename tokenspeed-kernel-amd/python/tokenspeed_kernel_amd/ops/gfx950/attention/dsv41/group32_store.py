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

"""Group-32 E4M3 stores of DeepSeek V4.1 attention outputs for GFX950.

The MXFP8 wo_a (``grouped_mxfp8_projection_quantize_fp8`` on the E4M3 copy of
wo_a) reads its input as E4M3 codes ``[T, H * 512]`` with one UE8M0 byte
``[T, H * 16]`` a 32-channel group. An attention epilogue that writes those
directly, instead of its BF16 rows, saves the BF16 write, its re-read and a
separate quantize launch. Ported from the DEP8 C=1024 campaign's r3-woa-fuse
(``19248c659bfba5e6748360a646f1f313aab04677`` and
``60722029cefe5a905937f1acbc7350f8f19fae52`` on
``users/jerryyin/dsv41-dep8-token-time``), whose rule the eight-wave decode
kernel's ``_store_group32_e4m3`` also follows. (Not named ``group32``: that
module marks the DEP8 final build's tree to the served-suite tests.)
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon

__all__ = ["GROUP32_ZERO_BYTE", "group32_output", "store_group32_e4m3"]

# The UE8M0 byte quantize_fp8 writes for an all-zero group: max(0, 1e-4) / 448
# rounded up to a power of two (2 ** -22, biased 105).
GROUP32_ZERO_BYTE = 105


def group32_output(
    out_group32: tuple[torch.Tensor, torch.Tensor], tokens: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check a group-32 destination of ``tokens`` rows of ``heads`` x 512
    outputs: contiguous E4M3 codes ``[tokens, heads * 512]`` (or ``[tokens,
    heads, 512]``) and uint8 bytes ``[tokens, heads * 16]``, on one device.
    Returns the codes as ``[tokens, heads, 512]`` and the bytes."""
    codes, scales = out_group32
    if (
        codes.dtype != torch.float8_e4m3fn
        or codes.shape[:1] != (tokens,)
        or codes.numel() != tokens * heads * 512
        or not codes.is_contiguous()
    ):
        raise ValueError("group-32 codes must be contiguous E4M3 [T, H * 512]")
    if (
        scales.dtype != torch.uint8
        or tuple(scales.shape) != (tokens, heads * 16)
        or not scales.is_contiguous()
    ):
        raise ValueError("group-32 scales must be contiguous uint8 [T, H * 16]")
    if codes.device != scales.device:
        raise ValueError("group-32 codes and scales must share a device")
    return codes.view(tokens, heads, 512), scales


@gluon.jit
def store_group32_e4m3(
    values,
    codes_ptr,
    scales_ptr,
    head_base,
    num_heads,
    stride_codes_h,
    ROWS: gl.constexpr,
    DIMS: gl.constexpr,
    DIM_BASE: gl.constexpr,
):
    """Store BF16 ``values`` [ROWS heads, DIMS] (head dims DIM_BASE ..
    DIM_BASE + DIMS of 512) as group-32 E4M3 codes and UE8M0 bytes.

    ``values`` is in a blocked layout whose 32-dim groups lie in one lane or
    in adjacent lanes; its rows are heads ``head_base`` onwards. ``codes_ptr``
    points at the token's codes (head h, dim d at ``h * stride_codes_h + d``),
    ``scales_ptr`` at its bytes (16 a head). Heads at or past ``num_heads``
    store nothing.

    The rule is ``gluon_quantize_fp8_group32_ue8m0_gfx950``'s (``quantize_fp8``
    with token groups of 32 and UE8M0 scales) on the BF16 values: the byte
    rounds ``max(amax, 1e-4) / 448`` up to a power of two by its FP32 bits,
    and each value is multiplied by that power's exact reciprocal, so codes
    and bytes equal that quantizer's on the BF16 rows.
    """
    layout: gl.constexpr = values.type.layout
    groups = gl.reshape(values.to(gl.float32), [ROWS, DIMS // 32, 32])
    amax = gl.maximum(gl.max(gl.abs(groups), 2), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.reshape(
        (groups * gl.expand_dims(inverse, 2)).to(gl.float8e4nv), [ROWS, DIMS]
    )
    codes = gl.convert_layout(codes, layout)
    heads = head_base + gl.arange(0, ROWS, layout=gl.SliceLayout(1, layout))
    dims = DIM_BASE + gl.arange(0, DIMS, layout=gl.SliceLayout(0, layout))
    gl.amd.cdna4.buffer_store(
        codes,
        codes_ptr,
        (heads[:, None] * stride_codes_h + dims[None, :]).to(gl.int32),
        mask=(heads < num_heads)[:, None],
    )
    scale_layout: gl.constexpr = gl.SliceLayout(2, groups.type.layout)
    scale_heads = head_base + gl.arange(0, ROWS, gl.SliceLayout(1, scale_layout))
    scale_groups = DIM_BASE // 32 + gl.arange(
        0, DIMS // 32, gl.SliceLayout(0, scale_layout)
    )
    gl.amd.cdna4.buffer_store(
        exponent.to(gl.uint8),
        scales_ptr,
        (scale_heads[:, None] * 16 + scale_groups[None, :]).to(gl.int32),
        mask=(scale_heads < num_heads)[:, None],
    )
