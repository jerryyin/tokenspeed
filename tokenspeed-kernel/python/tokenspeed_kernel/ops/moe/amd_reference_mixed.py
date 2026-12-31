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

# Adapted from vllm-project/vllm 124544149d2b97548cbac09ded95dbe51da9255f
# vllm/models/deepseek_v4/amd/{mega_moe,model}.py,
# vllm/models/deepseek_v41/amd/{akr_experts,akr_moe}.py and
# vllm/distributed/device_communicators/all2all.py.
# Changed to bind live Petit slot views and use TokenSpeed's group metadata.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# See thirdparty/vllm_recoverssm/LICENSE.

"""Opt-in V4.1 mixed EXPERIMENT. One MoRI heap and one MegaMoEV2 per worker.

The target uses the control's 48 local slots, already covered by AITER's
v41_flash_ep8 profile. The heap lives until exit. No memory saver or graphs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.ops.moe.amd_reference_decode import CAPACITY as DECODE_ROWS
from tokenspeed_kernel.regions import RegionKey, RegionRow, RegionTable, Span

CAPACITY = 32768
REGIONS = RegionTable(
    name="V4.1 reference mixed",
    switch="TOKENSPEED_DSV41_REFERENCE_MIXED",
    rows=(RegionRow("large_m", "gfx950", "*", rows=Span(DECODE_ROWS + 1, CAPACITY)),),
)


def mixed_maximum(ctx, *, capturing):
    """Use replicated counts only, including on idle and locally decoding ranks."""
    if capturing or ctx.query_shard is not None or ctx.all_decode_or_idle:
        return None
    counts = ctx.collective_global_num_tokens
    if counts is None:
        # After local CED narrowing the original table remains a common
        # upper bound. Never replace one entry with this rank's local rows.
        counts = ctx.global_num_tokens
    decodes = ctx.global_num_decodes
    if (
        counts is None
        or len(counts) != 8
        or min(counts) < 0
        or decodes is None
        or len(decodes) != 8
        or not any(decodes)
        or any(d < 0 or d > n for d, n in zip(decodes, counts))
    ):
        return None
    maximum = max(counts)
    key = RegionKey("gfx950", "v41", "ep8", rows=maximum)
    return maximum if REGIONS.lookup(key) == "large_m" else None


def expert_views(slots):
    """Expose the N16 bank as AITER's shuffled weights and flat scale matrices."""
    gate, gate_scale, down, down_scale = slots
    n = gate.shape[0]
    return (
        gate.view(n, 4608, 2560),
        gate_scale.view(n * 4608, 160),
        down.view(n, 5120, 1152),
        down_scale.view(n * 5120, 72),
    )


def check_packages():
    """Reject a foreign image ABI before importing either native package."""
    from importlib.metadata import PackageNotFoundError, distribution

    from packaging.tags import sys_tags

    tags = {str(tag) for tag in sys_tags()}
    for name, version in (
        ("amd-mori", "1.2.4"),
        ("amd-aiter", "0.1.31.post1"),
        ("flydsl", "0.5.5"),
        ("amd-kernels", "20261215.1+4e5d7fd"),
    ):
        requirement = f"Mixed EXPERIMENT requires compatible {name}=={version}"
        try:
            dist = distribution(name)
        except PackageNotFoundError as error:
            raise RuntimeError(requirement) from error
        wheel = dist.read_text("WHEEL") or ""
        if dist.version != version or not any(
            line.removeprefix("Tag: ") in tags for line in wheel.splitlines()
        ):
            raise RuntimeError(requirement)


def prepare_runtime(group, weights, layers):
    """Initialize collectively once, after loading and before KV sizing."""
    check_packages()
    if os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "64G") != "64G":
        raise ValueError("Mixed EXPERIMENT requires MORI_SHMEM_HEAP_SIZE=64G")
    import mori.shmem as ms
    from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

    rank = torch.distributed.get_rank(group)
    if (
        torch.distributed.get_world_size(group) != 8
        or weights[0].device != torch.device("cuda", rank)
        or weights[0].shape[0] != 48
    ):
        raise ValueError("Expected eight local devices in EP rank order and 48 slots")
    torch._C._distributed_c10d._register_process_group("mori", group)
    if ms.shmem_torch_process_group_init("mori") != 0:
        raise RuntimeError("MoRI shmem initialization failed")
    runtime = MegaMoEV2(
        rank=rank,
        world_size=8,
        model_dim=5120,
        inter_dim=2304,
        experts=384,
        topk=6,
        quant="a8w4",
        w1=weights[0],
        w1_scale=weights[1],
        w2=weights[2],
        w2_scale=weights[3],
        max_tok_per_rank=CAPACITY,
        swiglu_limit=10.0,
        routed=True,
        large_m_state_slots=layers,
    )
    if not runtime.large_m_available or runtime.small_m_mtpr > DECODE_ROWS:
        raise RuntimeError("Mixed EXPERIMENT requires the large-input MegaMoEV2 route")
    return runtime


@dataclass(frozen=True)
class MixedLayer:
    runtime: Any
    slot: int
    weights: tuple[torch.Tensor, ...]
    router: Any

    def routed(self, x, weights, ids, maximum):
        self.runtime.bind_layer(self.slot, *self.weights)
        return self.runtime.forward(
            x.contiguous(),
            weights.float().contiguous(),
            ids.int().contiguous(),
            max_tokens=maximum,
        )


def prepare_layers(layers, group):
    """Bind one protocol slot per target layer, sharing the decode bank."""
    runtime = None
    for slot, layer in enumerate(layers):
        moe = layer.ffn
        weights = expert_views(moe.experts._moe_backend_state.decode_slots)
        if runtime is None:
            runtime = prepare_runtime(group, weights, len(layers))
        if layer.decode_layer is not None:
            router = layer.decode_layer.router
        else:
            from amd_kernels.moe import prepare_router_topk

            router = prepare_router_topk(
                moe.gate.weight.detach(),
                moe.gate.e_score_correction_bias.detach(),
                moe.experts.top_k,
            )
            if isinstance(router, str):
                raise RuntimeError(router)
        layer.mixed_layer = MixedLayer(runtime, slot, weights, router)
