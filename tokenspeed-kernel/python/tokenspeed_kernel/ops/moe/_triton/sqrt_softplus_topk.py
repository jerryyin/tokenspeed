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

"""Portable DeepSeek V4 sqrt-softplus expert routing."""

from __future__ import annotations

import os

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.ops.moe._triton.replica_hash import hashed_replica_slots

# One 64-lane wave a token. Each selected expert is a max, a min and a sum
# over the token's experts (and a renormalizing sum over the top-k): on one
# wave every reduction combines in registers across lanes; on four (the
# earlier launch) each crossed the waves through LDS with a barrier, 19 a
# token (vLLM's top-6 also runs one wave a token). The values combined do
# not change: max and min are exact, the per-rank sum adds one nonzero score
# to zeros, and the BLOCK_K-lane renormalizing sum lies within one wave at
# any count, so the ids and weights are the same bits.
# TOKENSPEED_SQRT_SOFTPLUS_TOPK_WARPS=4 (read once at import; unset: 1)
# launches the four-wave program instead, the launch before one wave a token.
TOPK_NUM_WARPS_ENV = "TOKENSPEED_SQRT_SOFTPLUS_TOPK_WARPS"


def topk_num_warps_from_env(environ=os.environ) -> int:
    """``TOKENSPEED_SQRT_SOFTPLUS_TOPK_WARPS`` as 1 or 4 (1 unset or empty)."""
    value = environ.get(TOPK_NUM_WARPS_ENV, "").strip() or "1"
    if value not in ("1", "4"):
        raise ValueError(f"{TOPK_NUM_WARPS_ENV} must be 1 or 4, got {value!r}")
    return int(value)


TOPK_NUM_WARPS = topk_num_warps_from_env()
# The issue priority (AMD s_setprio, 0-3) a token's wave runs at; 0 is the
# hardware's default. A decode layer forks the shared expert onto another
# stream before the router (TOKENSPEED_DSV41_SHARED_JOIN_MAIN), so the top-k's
# waves share SIMDs with the shared expert's gate/up MXFP8 GEMM (prio 0) and
# wait behind its waves for issue slots. A higher priority issues the top-k's
# instructions first; the values computed do not change.
# TOKENSPEED_SQRT_SOFTPLUS_TOPK_PRIORITY=N (0-3; unset: 0) sets it, opt-in:
# beside that GEMM in a 40-layer two-stream graph priority 3 shortened the
# one-wave top-k at DEP8 decode rows and left the GEMM unchanged, the top-k
# alone level; Mix rows were not measured.
TOPK_PRIORITY_ENV = "TOKENSPEED_SQRT_SOFTPLUS_TOPK_PRIORITY"


def topk_priority_from_env(environ=os.environ) -> int:
    """``TOKENSPEED_SQRT_SOFTPLUS_TOPK_PRIORITY`` as an int in 0-3 (0 unset)."""
    value = environ.get(TOPK_PRIORITY_ENV, "").strip() or "0"
    if value not in ("0", "1", "2", "3"):
        raise ValueError(f"{TOPK_PRIORITY_ENV} must be 0, 1, 2 or 3, got {value!r}")
    return int(value)


TOPK_PRIORITY = topk_priority_from_env()


@triton.jit(do_not_specialize=["remap_salt", "remap_num_logical"])
def _sqrt_softplus_topk_kernel(
    logits_ptr,
    bias_ptr,
    hash_ptr,
    ids_ptr,
    weights_ptr,
    experts_ptr,
    scores_ptr,
    logits_stride_m,
    logits_stride_e,
    bias_stride,
    hash_stride_m,
    hash_stride_k,
    scale,
    EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HASH: tl.constexpr,
    BIAS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    NEED_SCORES: tl.constexpr,
    remap_replicas_ptr=None,
    remap_count_ptr=None,
    remap_salt=None,
    remap_num_logical=None,
    REMAP_REPLICAS: tl.constexpr = 0,
    PRIORITY: tl.constexpr = 0,
    logits_stride_s=None,
    SPLITS: tl.constexpr = 1,
    SPLITS_P2: tl.constexpr = 1,
):
    """Write expert ids and sqrt-softplus weights using top-k or hash routing.

    REMAP_REPLICAS > 0 writes each id as its expert slot instead
    (``dispatch_topk_ids_hashed`` over a ``[num_logical, REMAP_REPLICAS]``
    table); without it the remap arguments are None and compile away.
    PRIORITY > 0 (AMD only) raises the wave's issue priority first.
    SPLITS > 1 reads FP32 split-K partials ``[SPLITS, tokens, experts]``
    (``logits_stride_s`` apart) and adds them in slice order: slice 0, then
    + slice 1, ...; with one slice the stride is None and compiles away."""
    if PRIORITY == 1:
        tl.inline_asm_elementwise(
            "s_setprio 1", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
    elif PRIORITY == 2:
        tl.inline_asm_elementwise(
            "s_setprio 2", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
    elif PRIORITY == 3:
        tl.inline_asm_elementwise(
            "s_setprio 3", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )
    token = tl.program_id(0)
    expert = tl.arange(0, BLOCK_E)
    logits = tl.load(
        logits_ptr + token * logits_stride_m + expert * logits_stride_e,
        mask=expert < EXPERTS,
        other=0,
    ).to(tl.float32)
    if SPLITS > 1:
        # Every slice in one load (all in flight at once: a load a slice,
        # each waited on before the next add, cost about 0.4 us a slice),
        # then added in slice order, each slice taken out exactly (a sum of
        # one value and zeros).
        split = tl.arange(0, SPLITS_P2)[:, None]
        block = tl.load(
            logits_ptr
            + split * logits_stride_s
            + token * logits_stride_m
            + expert[None, :] * logits_stride_e,
            mask=(split < SPLITS) & (expert[None, :] < EXPERTS),
            other=0,
        )
        logits = tl.sum(tl.where(split == 0, block, 0.0), 0)
        for s in tl.static_range(1, SPLITS):
            logits += tl.sum(tl.where(split == s, block, 0.0), 0)
    softplus = tl.maximum(logits, 0.0) + libdevice.log1p(tl.exp(-tl.abs(logits)))
    scores = tl.sqrt(tl.where(logits > 20.0, logits, softplus))
    if NEED_SCORES:
        tl.store(scores_ptr + token * EXPERTS + expert, scores, mask=expert < EXPERTS)
    lanes = tl.arange(0, BLOCK_K)
    chosen_ids = tl.full((BLOCK_K,), -1, tl.int32)
    chosen_weights = tl.zeros((BLOCK_K,), tl.float32)
    if HASH:
        input_id = tl.load(ids_ptr + token).to(tl.int64)
    else:
        choice = scores
        if BIAS:
            choice += tl.load(
                bias_ptr + expert * bias_stride, mask=expert < EXPERTS, other=0
            )
        choice = tl.where(choice == choice, choice, float("inf"))
        remaining = expert < EXPERTS
    for rank in tl.static_range(TOPK):
        if HASH:
            selected = tl.load(
                hash_ptr + input_id * hash_stride_m + rank * hash_stride_k
            ).to(tl.int32)
        else:
            max_choice = tl.max(
                tl.where(remaining, choice, -float("inf")),
                0,
            )
            selected = tl.min(
                tl.where(
                    remaining & (choice == max_choice),
                    expert,
                    EXPERTS,
                ),
                0,
            )
            remaining = remaining & (expert != selected)
        weight = tl.sum(tl.where(expert == selected, scores, 0.0), 0)
        chosen_ids = tl.where(lanes == rank, selected, chosen_ids)
        chosen_weights = tl.where(lanes == rank, weight, chosen_weights)
    if RENORMALIZE:
        chosen_weights /= tl.maximum(tl.sum(chosen_weights, 0), 1.1754943508222875e-38)
    chosen_weights *= scale
    if REMAP_REPLICAS > 0:
        chosen_ids = hashed_replica_slots(
            chosen_ids.to(tl.int64),
            token.to(tl.int64) * TOPK + lanes.to(tl.int64),
            remap_replicas_ptr,
            remap_count_ptr,
            remap_salt,
            remap_num_logical,
            lanes < TOPK,
            REMAP_REPLICAS,
        ).to(tl.int32)
    tl.store(weights_ptr + token * TOPK + lanes, chosen_weights, mask=lanes < TOPK)
    tl.store(experts_ptr + token * TOPK + lanes, chosen_ids, mask=lanes < TOPK)


def triton_sqrt_softplus_topk(
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    hash_indices_table: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    need_scores: bool,
    routed_scaling_factor: float,
    weights_dtype: torch.dtype,
    route_remap: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    *,
    num_warps: int = TOPK_NUM_WARPS,
    priority: int = TOPK_PRIORITY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select experts using the sqrt-softplus routing contract.

    Args:
        router_logits: Floating-point logits shaped [tokens, experts], or
            FP32 split-K partials shaped [splits, tokens, experts] whose sum
            over dim 0, added in slice order, is the logits (a split-K
            router GEMM's output).
        top_k: Number of routes per token.
        renormalize: Normalize selected unbiased scores to sum to one.
        correction_bias: Optional selection-only bias, one value per expert.
        hash_indices_table: Optional [vocabulary, top_k] expert lookup table.
        input_ids: Token ids indexing the hash table.
        need_scores: Materialize all sqrt-softplus scores when true.
        routed_scaling_factor: FP32 multiplier applied after normalization.
        weights_dtype: FP32 or BF16 storage, converted only after scaling.
        route_remap: Optional ``(replicas, num_replicas, salt)``: the ids are
            written as ``dispatch_topk_ids_hashed``'s expert slots over these
            int32 ``[num_logical, X]`` / ``[num_logical]`` tables, in this
            launch; the weights are unchanged.
        num_warps: Waves a token's program runs on (``TOPK_NUM_WARPS``; the
            ids and weights are the same bits at any count).
        priority: The waves' issue priority, 0-3 (``TOPK_PRIORITY``; AMD
            s_setprio, ignored elsewhere; the same bits at any priority).

    Returns:
        Route weights in weights_dtype, INT32 expert ids (or slots), and FP32 scores
        (or the unused input logits when need_scores is false).
    """
    if router_logits.ndim == 3:
        if router_logits.dtype != torch.float32:
            raise ValueError("router logit partials must be float32")
        if need_scores:
            raise ValueError("router logit partials do not return scores")
        splits = router_logits.shape[0]
    elif router_logits.ndim == 2:
        splits = 1
    else:
        raise ValueError(
            "router_logits must have shape [tokens, experts] or "
            "[splits, tokens, experts]"
        )
    if not router_logits.is_cuda:
        raise RuntimeError("Triton DSV4 routing requires GPU tensors")
    tokens, experts = router_logits.shape[-2:]
    if splits == 0:
        raise ValueError("router logit partials need at least one slice")
    if not 0 < top_k <= experts:
        raise ValueError("top_k must be between one and the number of experts")
    if priority not in (0, 1, 2, 3):
        raise ValueError("priority must be 0, 1, 2 or 3")
    bias_routing = correction_bias is not None and hash_indices_table is None
    if bias_routing and correction_bias.device != router_logits.device:
        raise ValueError("correction_bias must share the router_logits device")
    weights = torch.empty(
        (tokens, top_k), dtype=weights_dtype, device=router_logits.device
    )
    ids = torch.empty((tokens, top_k), dtype=torch.int32, device=router_logits.device)
    scores = (
        torch.empty((tokens, experts), dtype=torch.float32, device=router_logits.device)
        if need_scores
        else router_logits
    )
    # One slice reads as plain logits (the same launch as a 2-D input).
    split_kwargs = (
        dict(
            logits_stride_s=router_logits.stride(0),
            SPLITS=splits,
            SPLITS_P2=triton.next_power_of_2(splits),
        )
        if splits > 1
        else {}
    )
    if tokens:
        _sqrt_softplus_topk_kernel[(tokens,)](
            router_logits,
            correction_bias,
            hash_indices_table,
            None if input_ids is None else input_ids.contiguous(),
            weights,
            ids,
            scores,
            router_logits.stride(-2),
            router_logits.stride(-1),
            correction_bias.stride(0) if bias_routing else 0,
            hash_indices_table.stride(0) if hash_indices_table is not None else 0,
            hash_indices_table.stride(1) if hash_indices_table is not None else 0,
            float(routed_scaling_factor),
            EXPERTS=experts,
            TOPK=top_k,
            BLOCK_E=triton.next_power_of_2(experts),
            BLOCK_K=triton.next_power_of_2(top_k),
            HASH=hash_indices_table is not None,
            BIAS=bias_routing,
            RENORMALIZE=renormalize,
            NEED_SCORES=need_scores,
            num_warps=num_warps,
            PRIORITY=priority if torch.version.hip is not None else 0,
            **_route_remap_kwargs(route_remap),
            **split_kwargs,
        )
    return weights, ids, scores


def _route_remap_kwargs(
    route_remap: tuple[torch.Tensor, torch.Tensor, int] | None,
) -> dict:
    """The kernel's remap arguments; none (the plain kernel) without a remap."""
    if route_remap is None:
        return {}
    replicas, num_replicas, salt = route_remap
    return dict(
        remap_replicas_ptr=replicas,
        remap_count_ptr=num_replicas,
        remap_salt=salt,
        remap_num_logical=replicas.shape[0],
        REMAP_REPLICAS=replicas.shape[1],
    )
