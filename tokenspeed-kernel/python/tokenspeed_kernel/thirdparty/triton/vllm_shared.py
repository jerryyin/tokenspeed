# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

"""Adapted from vllm-project/vllm 124544149d2b97548cbac09ded95dbe51da9255f,
vllm/models/deepseek_v4/amd/silu_and_mul_mxfp8.py (Apache-2.0, see
thirdparty/vllm_recoverssm/LICENSE). Specialize to clamped Flash decode,
with a runtime row count and TokenSpeed's Triton.
"""

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _silu_and_mul_mxfp8_kernel(
    X, Q, S, M, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, TINY: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = rows[:, None] < M
    offsets = rows[:, None] * (2 * D) + cols[None, :]
    gate = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
    up = tl.load(X + offsets + D, mask, other=0.0).to(tl.float32)
    gate = tl.minimum(gate, 10.0)
    up = tl.minimum(tl.maximum(up, -10.0), 10.0)
    # The unfused activation rounds to BF16 before finding the group maximum.
    y = (gate / (1.0 + tl.exp(-gate)) * up).to(tl.bfloat16)
    blocks = tl.reshape(y.to(tl.float32), (BM, BN // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=2), TINY)
    sb = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
    q = tl.reshape(blocks * tl.exp2(127.0 - sb)[:, :, None], (BM, BN))
    tl.store(Q + rows[:, None] * D + cols[None, :], q.to(Q.dtype.element_ty), mask)
    groups = tl.program_id(1) * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(S + rows[:, None] * (D // 32) + groups[None, :], sb.to(tl.uint8), mask)


def silu_and_mul_mxfp8(x):
    """Quantize contiguous BF16 gate/up [M, 4608] into E4M3 and E8M0 rows."""
    m, d = len(x), 2304
    bm, bn, warps = (1, 256, 1) if m <= 256 else (16, 128, 4)
    q = x.new_empty((m, d), dtype=torch.float8_e4m3fn)
    s = x.new_empty((m, d // 32), dtype=torch.uint8)
    _silu_and_mul_mxfp8_kernel[(triton.cdiv(m, bm), d // bn)](
        x, q, s, m, d, bm, bn, torch.finfo(torch.float32).tiny, num_warps=warps
    )
    return q, s
