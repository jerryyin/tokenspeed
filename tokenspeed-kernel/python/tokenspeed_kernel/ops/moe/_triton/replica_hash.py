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

"""Triton kernel of the per-route hashed replica choice (``dispatch_topk_ids_hashed``)."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

_BLOCK = 1024


@triton.jit
def hashed_replica_slots(
    logical,
    route,
    replicas_ptr,
    count_ptr,
    salt,
    num_logical,
    mask,
    MAX_REPLICAS: tl.constexpr,
):
    """Each route's slot: ``logical`` (int64 ids, any value) clamped into the
    table, then replica ``(hash32(route, salt) >> 8) % count`` of it, where
    ``route`` (int64) is the flat route index token * top_k + k. Lanes off
    ``mask`` load nothing. The replica choice of ``dispatch_topk_ids_hashed``,
    shared by its kernel and the router top-k epilogues that apply it."""
    # Clamp into the table: a padded replay's filler rows may hold any id.
    logical = tl.minimum(tl.maximum(logical, 0), num_logical - 1)
    if MAX_REPLICAS == 1:
        column = tl.zeros_like(logical)
    else:
        count = tl.load(count_ptr + logical, mask=mask, other=1).to(tl.int64)
        # vLLM's hash32 of the flat route index token * top_k + k.
        h = (route * 2654435761 + salt) & 0xFFFFFFFF
        h = h ^ (h >> 15)
        h = (h * 2246822519) & 0xFFFFFFFF
        h = h ^ (h >> 13)
        column = (h >> 8) % count
    return tl.load(replicas_ptr + logical * MAX_REPLICAS + column, mask=mask, other=0)


@triton.jit(do_not_specialize=["n", "salt", "num_logical"])
def _dispatch_topk_ids_hashed_kernel(
    ids_ptr,
    replicas_ptr,
    count_ptr,
    out_ptr,
    n,
    salt,
    num_logical,
    MAX_REPLICAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n
    logical = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    physical = hashed_replica_slots(
        logical, offs, replicas_ptr, count_ptr, salt, num_logical, mask, MAX_REPLICAS
    )
    tl.store(out_ptr + offs, physical.to(out_ptr.dtype.element_ty), mask=mask)


def triton_dispatch_topk_ids_hashed(
    topk_ids: torch.Tensor,
    replicas: torch.Tensor,
    num_replicas: torch.Tensor,
    salt: int,
) -> torch.Tensor:
    """One launch: ``topk_ids``' logical ids mapped to hashed replicas.

    Args:
        topk_ids: ``[tokens, top_k]`` logical ids (int32 or int64), contiguous.
        replicas: ``[num_logical, X]`` int32 replica slots, ``-1`` padded.
        num_replicas: ``[num_logical]`` int32 valid replicas per row.
        salt: The 32-bit salt of the hash.

    Returns:
        ``[tokens, top_k]`` physical ids in ``topk_ids``' dtype.
    """
    ids = topk_ids.contiguous()
    out = torch.empty_like(ids)
    n = ids.numel()
    if n:
        _dispatch_topk_ids_hashed_kernel[(triton.cdiv(n, _BLOCK),)](
            ids,
            replicas,
            num_replicas,
            out,
            n,
            salt,
            replicas.shape[0],
            MAX_REPLICAS=replicas.shape[1],
            BLOCK=_BLOCK,
            num_warps=4,
        )
    return out
