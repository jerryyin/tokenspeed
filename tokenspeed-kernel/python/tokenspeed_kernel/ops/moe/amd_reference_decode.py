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

# Portions adapted from vllm-project/vllm at
# 124544149d2b97548cbac09ded95dbe51da9255f, vllm/models/deepseek_v41/amd/
# akr_experts.py, akr_moe.py, akr_attn.py, akr_mla.py, akr_draft.py and
# akr_mhc.py. Query and output fallbacks follow rocm.py, akr_routes.py,
# vllm/models/deepseek_v41/attention.py and
# vllm/model_executor/kernels/linear/mxfp8/{rocm_native,rocm_block32_gemm}.py.
# Changed to use native N16 weights, TokenSpeed placement, graph masks and
# delayed residuals, and to reuse the model's existing query and output weight shuffles.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# See thirdparty/vllm_recoverssm/LICENSE for the Apache license.

"""DeepSeek V4.1 EP8 decode experiment.

Calls Inferact/amd-kernels at 4e5d7fd49383a6e4599393acd5ef8659a22cb30c
for the persistent expert exchange, router and mHC boundaries. Its IPC
pool lives until worker exit. Never prepare it in a memory-saver worker.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

import torch
from tokenspeed_kernel.regions import (
    RegionKey,
    RegionRow,
    RegionTable,
    Span,
    platform_tag,
)

# The table describes eligibility. Only an explicit 1 opts in, even inside it.
CAPACITY = 1024
REGIONS = RegionTable(
    name="V4.1 reference decode",
    switch="TOKENSPEED_DSV41_REFERENCE_DECODE",
    rows=(RegionRow("fused_ep8", "gfx950", "*", rows=Span(1, CAPACITY)),),
)

# No measured region. Only the reference decoder can opt in, at construction.
RECTANGULAR = RegionTable(
    name="V4.1 reference decode with rectangular target attention",
    switch="TOKENSPEED_DSV41_REFERENCE_DECODE_RECTANGULAR",
    rows=(),
    forced_impl="rectangular",
)


# Eligibility only. Above this range amd-kernels serves the prequantized
# projection itself (mxfp8_n32768_k1280/kernel.py, PREQUANT).
MAIN_QUERY = RegionTable(
    name="V4.1 rectangular target decode main query",
    switch="TOKENSPEED_DSV41_REFERENCE_DECODE_QUERY",
    rows=(RegionRow("flydsl", "gfx950", "*", rows=Span(1, 768), shape=(32768, 1280)),),
)


# Deferred postmix owns 1..64. The BF16 wo_a + wo_b pair starts at 769.
_WO_B_BF16_MIN_ROWS = 769
ATTENTION_OUTPUT = RegionTable(
    name="V4.1 rectangular target decode attention output",
    switch="TOKENSPEED_DSV41_REFERENCE_DECODE_OUTPUT",
    rows=(
        RegionRow(
            "flydsl",
            "gfx950",
            "*",
            rows=Span(65, _WO_B_BF16_MIN_ROWS - 1),
            shape=(5120, 8192),
        ),
    ),
)


SERIAL_SHARED = RegionTable(
    name="V4.1 rectangular target decode serial shared expert",
    switch="TOKENSPEED_DSV41_REFERENCE_DECODE_SHARED",
    rows=(),
    forced_impl="flydsl",
)


def supported(platform, hidden, inter, experts, top_k, world):
    return (
        REGIONS.lookup(RegionKey(platform, "v41", "ep8", rows=1)) == "fused_ep8"
        and (world, hidden, inter) == (8, 5120, 2304)
        and (experts, top_k) in ((384, 6), (128, 3))
    )


def decode_maximum(all_decode_or_idle, counts):
    """Use only group-wide metadata, even on an empty rank or a draft call."""
    if not all_decode_or_idle or counts is None or len(counts) != 8 or min(counts) < 0:
        return None
    maximum = max(counts)
    key = RegionKey("gfx950", "v41", "ep8", rows=maximum)
    return maximum if REGIONS.lookup(key) == "fused_ep8" else None


def pack_slots(layer):
    """AITER a16w4 byte order, before Petit pads 2304 columns to 2560."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (
        _shuffle_scale,
        _shuffle_weight,
        n16_mxfp4_shape,
    )

    slots = (
        _shuffle_weight(layer.w13_weight.detach().view(torch.uint8), gate_up=True),
        _shuffle_scale(layer.w13_weight_scale.detach().view(torch.uint8), gate_up=True),
        _shuffle_weight(layer.w2_weight.detach().view(torch.uint8), gate_up=False),
        _shuffle_scale(layer.w2_weight_scale.detach().view(torch.uint8), gate_up=False),
    )
    if n16_mxfp4_shape(*slots) != (layer.num_local_experts, 5120, 2304):
        raise ValueError("Unexpected V4.1 EP8 decode weight geometry")
    return slots


def prepare_head(weight):
    from amd_kernels.gemm import prepare_bf16_gemm

    return prepare_bf16_gemm(weight.detach(), shuffle=False)


def dense_weight(linear):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        preshuffle_mxfp8_decode_weight,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import _shuffle_scale

    # The stock dense scale shuffle differs from the N16 scale words.
    weight = linear.quant_method.decode_weight
    if weight is None:
        weight = preshuffle_mxfp8_decode_weight(linear.weight.detach())
    scale = linear.weight_scale_inv.detach().view(torch.uint8)
    return weight, _shuffle_scale(scale[None], gate_up=False).view_as(scale)


def project(x, weight, scales=None):
    """Try a tuned dense GEMM on BF16 or producer-quantized rows."""
    from amd_kernels import gemm

    if weight is None or not x.is_contiguous() or not len(x):
        return None
    if scales is None:
        if x.dtype == torch.bfloat16 and gemm.mxfp8_linear_blocker(x, *weight) is None:
            return gemm.mxfp8_linear(x, *weight)
    elif (
        x.dtype == torch.float8_e4m3fn
        and scales.dtype == torch.uint8
        and scales.is_contiguous()
        and scales.shape == (len(x), x.shape[1] // 32)
        and gemm.mxfp8_gemm_blocker(x, scales, *weight) is None
    ):
        return gemm.mxfp8_gemm(x, scales, *weight, torch.bfloat16)
    return None


def project_query(codes, scales, weight, *, fallback):
    """Try the reference prequantized entry first, then its dual-norm fallback."""
    q = project(codes, weight, scales)
    if q is None and fallback is not None:
        return fallback(codes, scales)
    return q


def grouped_weight(weight, scales):
    """Keep wo_a's original 32x32 checkpoint scales, before row expansion."""
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        preshuffle_mxfp8_decode_weight,
    )

    return preshuffle_mxfp8_decode_weight(weight), scales.view(8, 32, 128)


def warmup_output(grouped, down):
    """Prepare both wo_a outputs and the BF16-input wo_b before graph capture."""
    from amd_kernels import gemm

    # The BF16 wrapper forwards out=None positionally. Its cold input builder
    # accepts only the four tensors supplied by the grouped warm-up.
    weight, scales = grouped
    groups = scales.shape[0]
    gemm.warmup_mxfp8_grouped_gemm(
        weight.device, groups, weight.shape[0] // groups, weight.shape[1]
    )
    gemm.warmup_mxfp8_gemm_weight(*down, CAPACITY, torch.bfloat16)


def project_output(x, scales, grouped, down):
    """Run grouped wo_a and return wo_b's input, or a completed large-row output."""
    from amd_kernels import gemm

    x = x.flatten(1).contiguous()
    scales = scales.contiguous()
    if gemm.mxfp8_grouped_gemm_mxfp8_blocker(x, scales, *grouped) is not None:
        return None
    if (
        len(x) >= _WO_B_BF16_MIN_ROWS
        and gemm.mxfp8_grouped_gemm_blocker(x, scales, *grouped) is None
        and gemm.mxfp8_linear_blocker(x, *down) is None
    ):
        projected = gemm.mxfp8_grouped_gemm(x, scales, *grouped)
        return gemm.mxfp8_linear(projected, *down)
    return gemm.mxfp8_grouped_gemm_mxfp8(x, scales, *grouped)


def ragged_slots(slots, lengths):
    """Pack live slots in order, with a fixed-capacity tail outside indptr."""
    columns = torch.arange(slots.shape[1], device=slots.device)
    live = (columns < lengths[:, None]) & (slots >= 0)
    counts = live.sum(dim=1, dtype=torch.int32)
    indptr = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    # Invalid slots get distinct destinations after the valid prefix. No
    # nonzero(), data-dependent output size or host read during capture.
    valid = live.flatten()
    prefix = valid.cumsum(0)
    offsets = torch.where(
        valid,
        prefix - 1,
        indptr[-1] + torch.arange(valid.numel(), device=slots.device) - prefix,
    )
    packed = torch.empty_like(offsets, dtype=torch.int32)
    packed.scatter_(0, offsets, slots.flatten().int())
    return indptr, packed


def dual_norm(q, kv, q_norm, kv_norm):
    from amd_kernels.norm import rmsnorm_dual_mxfp8, rmsnorm_dual_mxfp8_blocker

    args = q, kv, q_norm.weight, kv_norm.weight, q_norm.variance_epsilon
    if (
        q_norm.variance_epsilon != kv_norm.variance_epsilon
        or q.stride(1) != 1
        or kv.stride(1) != 1
        or rmsnorm_dual_mxfp8_blocker(*args) is not None
    ):
        return None
    # wq_b gathers scales in complete groups of 32 rows.
    scales = q.new_empty(
        ((len(q) + 31) // 32 * 32, q.shape[1] // 32), dtype=torch.uint8
    )
    return rmsnorm_dual_mxfp8(*args, scale=scales[: len(q)])


def quantize_split_attention(out):
    """Keep the reference wo_a input when rectangular attention splits a row."""
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    codes, scales = quantize_fp8(
        out.flatten(1),
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
    )
    return codes.view_as(out), scales


def sparse_attention(
    q,
    main,
    slots,
    lengths,
    extra,
    extra_slots,
    extra_lengths,
    sink,
    scale,
    positions,
    rope,
    deferred,
    insert=None,
):
    """Read TokenSpeed's unit-scale E4M3 pages, preserving its selected keys."""
    from amd_kernels.attention import sparse_mla_decode, sparse_mla_decode_blocker
    from tokenspeed_kernel.ops.attention.dsv41 import rope_inplace

    if main is None or slots is None or lengths is None or sink is None:
        return None
    for cache, indices, counts in (
        (main, slots, lengths),
        (extra, extra_slots, extra_lengths),
    ):
        if cache is not None and (
            indices is None
            or counts is None
            or indices.ndim != 2
            or indices.shape[0] != len(q)
            or counts.shape != (len(q),)
            or cache.ndim != 3
            or cache.shape[-1] != 512
            or cache.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or cache.stride()[1:] != (512, 1)
            or cache.stride(0) % 512
            or cache.shape[1] & (cache.shape[1] - 1)
        ):
            return None
    if (
        q.shape[1:] != (64, 512)
        or q.dtype != torch.bfloat16
        or rope.dtype != torch.float32
        or rope.shape[1] != 64
        or sink.numel() < 64
        or positions.dtype not in (torch.int32, torch.int64)
        or rope.stride(1) != 1
        or positions.numel() < len(q)
    ):
        return None
    width = slots.shape[1] + (extra_slots.shape[1] if extra is not None else 0)
    query = torch.empty_like(
        q, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format
    )
    if sparse_mla_decode_blocker(query, main, keys_per_row=width) is not None:
        return None
    positions = positions.clamp_min(0).contiguous()
    unit = torch.ones(1, device=q.device, dtype=torch.float32)
    if insert is not None:
        from amd_kernels.attention import rope_fp8_kv_insert, rope_fp8_kv_insert_blocker

        kv, destinations = insert
        if (
            not deferred
            or not q.is_contiguous()
            or not rope.is_contiguous()
            or not kv.is_contiguous()
            or kv.dtype != torch.bfloat16
            or kv.shape != (len(q), 512)
            or destinations.dtype != torch.int64
            or not destinations.is_contiguous()
            or destinations.shape != (len(q),)
        ):
            return None
        args = q, kv, query, main, destinations, positions.long(), rope, unit, unit
        if rope_fp8_kv_insert_blocker(*args) is not None:
            return None
        # All fallback decisions precede the write. Only this kernel publishes KV.
        rope_fp8_kv_insert(*args)
    else:
        if deferred:
            q = rope_inplace(q.clone(), positions, rope, None)
        query.copy_(q.clamp(-448, 448))
    more = (None, None) if extra is None else ragged_slots(extra_slots, extra_lengths)
    codes = query.new_empty((len(q), 64 * 512))
    scales = codes.new_empty((len(q), 1024), dtype=torch.uint8)
    sparse_mla_decode(
        query,
        main,
        *ragged_slots(slots, lengths),
        extra,
        *more,
        sink.float().contiguous(),
        scale,
        unit,
        unit,
        positions,
        rope,
        codes,
        scales,
    )
    return codes.view_as(q), scales


def prepare_ep(slots, top_k, rank, group, ep):
    """Bind slot views. The first layer of each model opens and warms its pool."""
    from amd_kernels import __version__
    from amd_kernels.moe import fused_ep_expert_weights, prepare_expert_parallel

    if __version__ != "20261215.1+4e5d7fd":
        raise RuntimeError(
            f"Reference decode requires amd-kernels 20261215.1+4e5d7fd, got {__version__}"
        )

    n, hidden, inter = slots[0].shape[0], 5120, 2304
    weights = fused_ep_expert_weights(
        *slots, world=8, top_k=top_k, hidden=hidden, inter=inter, shuffled=True
    )
    if ep is None:
        ep = prepare_expert_parallel(
            rank,
            8,
            group,
            slots[0].device,
            hidden=hidden,
            inter=inter,
            top_k=top_k,
            experts_per_rank=n,
            max_tokens=CAPACITY,
        )
        if isinstance(ep, str):
            raise RuntimeError(ep)
        ep.warm_up(weights)
    return ep, weights


@dataclass(frozen=True)
class MixWeights:
    seam: torch.Tensor
    gates: torch.Tensor

    @classmethod
    def prepare(cls, fn, *, routed):
        from amd_kernels.gemm import mxfp8_postmix_pack_gate_weight
        from amd_kernels.norm import mhc_pack_gate_weight

        return cls(
            mhc_pack_gate_weight(fn),
            mxfp8_postmix_pack_gate_weight(fn, 5120, 2304 if routed else 8192, routed),
        )


def post_supported(codes, scales, projection, *, routed):
    from amd_kernels.gemm import mxfp8_postmix_gemm_blocker

    # The blocker needs only M, the weight shape and presence of routed rows.
    return (
        mxfp8_postmix_gemm_blocker(
            codes,
            scales,
            *projection,
            None,
            None,
            None,
            routed=True if routed else None,
        )
        is None
    )


@dataclass(frozen=True)
class DecodePost:
    """An attention output or shared down projection deferred into the next mix."""

    down: tuple[torch.Tensor, torch.Tensor]
    activation: tuple[torch.Tensor, torch.Tensor]
    routed: torch.Tensor | None

    @property
    def shape(self):
        return (len(self.activation[0]), self.down[0].shape[0])

    def finish(self, residual, post, comb):
        from amd_kernels.gemm import mxfp8_postmix_gemm

        return mxfp8_postmix_gemm(
            *self.activation,
            *self.down,
            residual,
            post.contiguous(),
            comb.contiguous(),
            routed=self.routed,
        )


# Adapted from ROCm/aiter 0.1.31.post1, ops/gemm_op_a8w8.py and
# csrc/py_itfs_cu/gemm_common.cu. Copyright (C) 2024-2026, Advanced Micro
# Devices, Inc. All rights reserved. MIT license as above.
_SHARED_SHAPES = ((4608, 5120), (5120, 2304))


@cache
def _flydsl_configs(shapes, span):
    """Resolve the projection group for each eligible physical row count."""
    path = files("aiter").joinpath(
        "configs",
        "model_configs",
        "dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv",
    )
    tuned = {shape: {} for shape in shapes}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            shape = int(row["N"]), int(row["K"])
            if (
                shape in tuned
                and row["gfx"] == "gfx950"
                and row["cu_num"] == "256"
                and row["w_scale_block"] == "32x32"
            ):
                table = tuned[shape]
                m = int(row["M"])
                if m not in table or float(row["us"]) < float(table[m]["us"]):
                    table[m] = row

    label = "shared expert" if shapes == _SHARED_SHAPES else f"attention {shapes[0]}"

    def lookup(table, m):
        power = 1 << (m - 1).bit_length()
        step = 16 if m <= 256 else 32
        fine = power if m < 16 else (m + step - 1) // step * step
        for rows in (m, fine, power):
            if rows in table:
                row = table[rows]
                if (
                    row["libtype"] != "flydsl"
                    or row["kernelId"] not in ("bmm", "mxfp8")
                    or not row["kernelName"]
                ):
                    raise ValueError(f"Unsupported {label} tuning: {row}")
                return row["kernelId"], row["kernelName"]
        raise ValueError(f"Missing {label} tuning for M={m}")

    return {
        m: tuple(lookup(table, m) for table in tuned.values())
        for m in range(span.lo, span.hi + 1)
    }


def _compact_shared_scale(scale):
    blocks = scale.detach().unflatten(0, (-1, 32))
    compact = blocks[:, 0].contiguous()
    if not torch.equal(blocks, compact[:, None].expand_as(blocks)):
        return None
    return compact.view(torch.float8_e8m0fnu)


class _FlydslProjection:
    gemm: Any
    bmm: Any

    @staticmethod
    def runners():
        from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8
        from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
            run_gemm_a8w8_mxfp8_gfx950,
        )

        return run_gemm_a8w8_mxfp8_gfx950, run_bmm_a8w8_mxfp8

    def project(self, codes, scales, projection, config):
        weight, block_scale = projection
        family, name = config
        m, k = codes.shape
        n = len(weight)
        out = codes.new_empty((m, n), dtype=torch.bfloat16)
        scales = scales.view(torch.float8_e8m0fnu)
        if family == "mxfp8":
            return self.gemm(codes, weight, scales, block_scale, out, name, "32x32")
        self.bmm(
            codes.view(m, 1, k),
            weight.view(1, n, k),
            scales.view(m, 1, k // 32),
            block_scale.unsqueeze(0),
            out.view(m, 1, n),
            kernel_name=name,
            x_scale_transposed=False,
        )
        return out


@dataclass(frozen=True)
class _AttentionProjection(_FlydslProjection):
    """A single prequantized GEMM using an existing decode weight."""

    projection: tuple[torch.Tensor, torch.Tensor]
    configs: dict
    gemm: Any
    bmm: Any

    @classmethod
    def _bind(cls, table, weight, scale):
        (region,) = table.rows
        if not (
            platform_tag() == region.platform
            and weight.is_cuda
            and weight.shape == region.shape
            and weight.dtype == torch.float8_e4m3fn
            and weight.is_contiguous()
            and scale.shape == (len(weight), weight.shape[1] // 32)
            and scale.dtype == torch.uint8
            and scale.device == weight.device
            and torch.cuda.get_device_properties(weight.device).multi_processor_count
            == 256
        ):
            return None
        compact = _compact_shared_scale(scale)
        if compact is None:
            logging.getLogger(__name__).warning(
                f"V4.1 EXPERIMENT: keeping the original {region.shape} projection because "
                "its scales vary within a 32-row block"
            )
            return None
        return cls(
            (weight, compact),
            _flydsl_configs((region.shape,), region.rows),
            *cls.runners(),
        )

    def __call__(self, codes, scales):
        weight, compact = self.projection
        m = len(codes)
        config = self.configs.get(m)
        if not (
            config is not None
            and codes.shape == (m, weight.shape[1])
            and codes.dtype == torch.float8_e4m3fn
            and scales.shape == (m, compact.shape[1])
            and scales.dtype == torch.uint8
            and codes.device == scales.device == weight.device
            and codes.is_contiguous()
            and scales.is_contiguous()
        ):
            return None
        return self.project(codes, scales, self.projection, config[0])


class MainQuery(_AttentionProjection):
    """EXPERIMENT. AITER fallback for the target dual-norm query only."""

    @classmethod
    def prepare(cls, top_k, attn):
        if not (
            MAIN_QUERY.forced()
            and REGIONS.forced()
            and RECTANGULAR.forced()
            and top_k == 6
            and attn.indexer is None
            and (attn.n_local_heads, attn.head_dim) == (64, 512)
        ):
            return None
        return cls._bind(MAIN_QUERY, attn.decode_q[0], attn.wq_b.weight_scale_inv)


class AttentionOutput(_AttentionProjection):
    """EXPERIMENT. AITER wo_b on the quantized grouped target output."""

    @classmethod
    def prepare(cls, top_k, attn):
        if not (
            ATTENTION_OUTPUT.forced()
            and REGIONS.forced()
            and RECTANGULAR.forced()
            and top_k == 6
            and (attn.n_local_heads, attn.head_dim, attn.n_local_groups) == (64, 512, 8)
        ):
            return None
        return cls._bind(
            ATTENTION_OUTPUT, attn.decode_wo_b[0], attn.wo_b.weight_scale_inv
        )


@dataclass(frozen=True)
class SerialShared(_FlydslProjection):
    """EXPERIMENT. Reuse dense_weight's 16x16 shuffle, not its N16 scales."""

    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]
    configs: dict
    gemm: Any
    bmm: Any

    @classmethod
    def prepare(cls, top_k, gate_up, down, gate_scale, down_scale):
        if not (
            top_k == 6
            and SERIAL_SHARED.forced()
            and REGIONS.forced()
            and RECTANGULAR.forced()
            and (gate_up.shape, down.shape) == _SHARED_SHAPES
            and torch.cuda.get_device_properties(gate_up.device).multi_processor_count
            == 256
        ):
            return None
        gate_scale = _compact_shared_scale(gate_scale)
        down_scale = _compact_shared_scale(down_scale)
        if gate_scale is None or down_scale is None:
            logging.getLogger(__name__).warning(
                "V4.1 EXPERIMENT: keeping the original shared expert because "
                "its scales vary within a 32-row block"
            )
            return None

        runners = cls.runners()
        return cls(
            (gate_up, gate_scale),
            (down, down_scale),
            _flydsl_configs(_SHARED_SHAPES, Span(1, CAPACITY)),
            *runners,
        )

    def __call__(self, codes, scales):
        from tokenspeed_kernel.thirdparty.triton.vllm_shared import silu_and_mul_mxfp8

        m = len(codes)
        if not (
            1 <= m <= CAPACITY
            and codes.shape == (m, 5120)
            and codes.dtype == torch.float8_e4m3fn
            and scales.shape == (m, 160)
            and scales.dtype == torch.uint8
            and codes.is_contiguous()
            and scales.is_contiguous()
        ):
            return None
        gate, down = self.configs[m]
        y = self.project(codes, scales, self.gate_up, gate)
        return self.project(*silu_and_mul_mxfp8(y), self.down, down)


@dataclass(frozen=True)
class DecodeLayer:
    ep: Any
    weights: Any
    router: Any
    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]
    attn_pack: MixWeights
    ffn_pack: MixWeights
    serial_shared: SerialShared | None

    @classmethod
    def prepare(cls, layer, group, ep):
        from amd_kernels.moe import prepare_router_topk
        from amd_kernels.norm import (
            warmup_mhc_post_collapse_rmsnorm,
            warmup_mhc_post_pre_rmsnorm,
        )

        moe = layer.ffn
        experts = moe.experts
        if ep is None:
            device = moe.gate.weight.device
            warmup_mhc_post_pre_rmsnorm(4, 5120, device)
            warmup_mhc_post_collapse_rmsnorm(4, 5120, device)
        ep, weights = prepare_ep(
            experts._moe_backend_state.decode_slots,
            experts.top_k,
            experts.ep_rank,
            group,
            ep,
        )
        router = prepare_router_topk(
            moe.gate.weight.detach(),
            moe.gate.e_score_correction_bias.detach(),
            experts.top_k,
        )
        if isinstance(router, str):
            raise RuntimeError(router)
        attn = layer.attn
        attn.decode_qkv = dense_weight(attn.wq_a_wkv)
        attn.decode_q = dense_weight(attn.wq_b)
        attn.decode_query = MainQuery.prepare(experts.top_k, attn)
        if attn.wo_b.weight.shape == (5120, 8192):
            attn.decode_wo_b = dense_weight(attn.wo_b)
            if attn.decode_wo_a is not None:
                warmup_output(attn.decode_wo_a, attn.decode_wo_b)
                attn.decode_output = AttentionOutput.prepare(experts.top_k, attn)
        shared = moe.shared_experts
        gate_up = dense_weight(shared.gate_up_proj)
        down = dense_weight(shared.down_proj)
        return cls(
            ep,
            weights,
            router,
            gate_up,
            down,
            MixWeights.prepare(layer.hc_attn_fn.detach(), routed=True),
            MixWeights.prepare(layer.hc_ffn_fn.detach(), routed=False),
            SerialShared.prepare(
                experts.top_k,
                gate_up[0],
                down[0],
                shared.gate_up_proj.weight_scale_inv,
                shared.down_proj.weight_scale_inv,
            ),
        )

    def shared_activation(self, inputs, gate_up_proj):
        """Produce the shared MXFP8 activation for the fused local post."""
        from amd_kernels.activation import clamp_silu_mul_mxfp8
        from amd_kernels.gemm import (
            mxfp8_gate_up_swiglu_mxfp8_prequant,
            mxfp8_gate_up_swiglu_mxfp8_prequant_blocker,
        )

        codes, scales = inputs
        if not post_supported(codes, scales, self.down, routed=True):
            return None
        if (
            len(codes) <= 16
            and mxfp8_gate_up_swiglu_mxfp8_prequant_blocker(
                codes, scales, *self.gate_up
            )
            is None
        ):
            return mxfp8_gate_up_swiglu_mxfp8_prequant(codes, scales, *self.gate_up)
        gate_up, _ = gate_up_proj(codes, scales, torch.bfloat16)
        return clamp_silu_mul_mxfp8(gate_up, 10.0)


def seam(residual, pre, pending, pack, scale, base, norm, eps, hc_eps, repeat):
    """Return the delayed post, next mixes and one shared MXFP8 input."""
    from amd_kernels.norm import mhc_post_pre_rmsnorm, mhc_post_pre_rmsnorm_blocker

    if not residual.is_contiguous() or mhc_post_pre_rmsnorm_blocker(residual):
        return None
    kwargs = dict(
        rms_eps=eps,
        hc_pre_eps=hc_eps,
        hc_sinkhorn_eps=hc_eps,
        hc_post_mult=2.0,
        norm_eps=norm.variance_epsilon,
        sinkhorn_repeat=repeat,
        quant=True,
    )
    if pending is not None and isinstance(pending.x, DecodePost):
        from amd_kernels.gemm import mxfp8_postmix_gates_gemm
        from amd_kernels.norm import mhc_gate_finish

        projection = pending.x
        residual, x, gates, _ = mxfp8_postmix_gates_gemm(
            *projection.activation,
            *projection.down,
            residual,
            pending.post.contiguous(),
            pending.comb.contiguous(),
            pre.contiguous(),
            pack.gates,
            routed=projection.routed,
        )
        return residual, *mhc_gate_finish(gates, x, scale, base, norm.weight, **kwargs)
    args = {}
    if pending is not None:
        if pending.reduce_group is not None or pending.addend is not None:
            return None
        args = dict(
            sublayer_out=pending.x.contiguous(),
            post_mix=pending.post.contiguous(),
            comb_mix=pending.comb.contiguous(),
        )
    return mhc_post_pre_rmsnorm(
        residual,
        pack.seam,
        scale,
        base,
        norm.weight,
        pre_mix=None if pre is None else pre.contiguous(),
        **kwargs,
        **args,
    )


def tail(residual, pre, pending, norm):
    from amd_kernels.norm import mhc_post_collapse_rmsnorm

    return mhc_post_collapse_rmsnorm(
        residual,
        pre.contiguous(),
        norm.weight,
        eps=norm.variance_epsilon,
        sublayer_out=pending.x.contiguous(),
        post_mix=pending.post.contiguous(),
        comb_mix=pending.comb.contiguous(),
    )[0]
