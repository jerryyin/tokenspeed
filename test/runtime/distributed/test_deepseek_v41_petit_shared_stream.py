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

"""Gluon Petit and the auxiliary-stream shared expert replay safely together.

A DeepSeek V4.1-Flash MoE layer (``DeepseekV41MoE``: 384 MXFP4 routed experts
through Gluon Petit at EP4, an MXFP8 shared expert, random weights) runs on
four gfx950 GPUs, one rank each. Its shared expert forks onto the auxiliary
stream before Petit. For each per-rank batch below, the test

* runs the layer eagerly on one stream (no auxiliary stream: the reference)
  and with its fork, and requires the same bits;
* captures one graph of the layer (a HIP graph with the fork in it) and
  replays it ``_REPLAYS`` times, refreshing the input before every replay,
  and requires every row of every replay to equal the eager one-stream rows
  bit for bit, within ``_TIMEOUT_S`` (a hang ends the run);
* checks that the shared expert's eager allocations on the auxiliary stream
  leave no ordinary allocator segment once drained and the cache is emptied,
  as a memory release does, and that the graph keeps replaying correctly
  afterwards.

Run with ``torchrun --nproc_per_node=4 -m pytest <this file>``; a single
process skips it.
"""

from __future__ import annotations

import faulthandler
import gc
import os
import time

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import current_platform
from transformers import PretrainedConfig

_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
_HIDDEN = 5120
_INTERMEDIATE = 2304
_EXPERTS = 384
_TOP_K = 6
# Per-rank rows of each case: decode-sized, uneven, and prefill-sized batches.
_COUNTS = ([1, 1, 1, 1], [8, 3, 16, 5], [64, 64, 64, 64], [256, 100, 7, 200])
_INPUT_SETS = 4
_REPLAYS = 10000
_TIMEOUT_S = 1200


def _mapping(rank: int):
    """``--data-parallel-size 4 --ep-size 4`` with attention and dense TP1."""
    from tokenspeed.runtime.distributed.mapping import Mapping

    return Mapping(
        rank=rank,
        world_size=_WORLD_SIZE,
        attn_tp_size=1,
        attn_dp_size=_WORLD_SIZE,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=_WORLD_SIZE,
        vision_tp_size=1,
        vision_dp_size=1,
        pp_size=1,
        nprocs_per_node=_WORLD_SIZE,
        nnodes=1,
    )


def _config() -> PretrainedConfig:
    return PretrainedConfig(
        vocab_size=129280,
        hidden_size=_HIDDEN,
        moe_intermediate_size=_INTERMEDIATE,
        n_routed_experts=_EXPERTS,
        n_shared_experts=1,
        num_experts_per_tok=_TOP_K,
        num_hash_layers=0,
        topk_method="noaux_tc",
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        hidden_act="silu",
        swiglu_limit=10.0,
        expert_dtype="fp4",
    )


def _quant():
    from tokenspeed.runtime.layers.quantization import Fp8Config
    from tokenspeed.runtime.models.deepseek_v41 import v41_mxfp8_config

    return v41_mxfp8_config(
        Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
            }
        )
    )


def _load_weights(moe, rank: int) -> None:
    """Random router, MXFP8 shared expert and MXFP4 routed experts, then the
    loader's post-processing (Petit's repack builds its workspace)."""
    generator = torch.Generator(device="cpu").manual_seed(1234 + rank)

    def randn(*shape: int, scale: float) -> torch.Tensor:
        return torch.randn(*shape, generator=generator) * scale

    gate = moe.gate
    gate.weight.data.copy_(randn(*gate.weight.shape, scale=0.05))
    gate.e_score_correction_bias.data.copy_(randn(_EXPERTS, scale=0.1))
    for linear in (moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj):
        linear.weight.data.copy_(
            randn(*linear.weight.shape, scale=0.5).to(linear.weight.dtype)
        )
        scales = linear.weight_scale_inv.data
        assert scales.element_size() == 1, scales.dtype
        scales.view(torch.uint8).fill_(122)  # 2**-5
        linear.quant_method.process_weights_after_loading(linear)
    experts = moe.experts
    for name, scale in (("w13", 118), ("w2", 120)):
        weight = getattr(experts, f"{name}_weight")
        weight.data.copy_(
            torch.randint(0, 256, weight.shape, generator=generator, dtype=torch.uint8)
        )
        getattr(experts, f"{name}_weight_scale").data.fill_(scale)
    moe.process_weights_after_loading(moe)
    experts.process_weights_after_loading(experts)


def _inputs(rows: int, rank: int, case: int, device) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(100 * case + rank)
    return [
        torch.randn(rows, _HIDDEN, generator=generator).to(device, torch.bfloat16)
        for _ in range(_INPUT_SETS)
    ]


def _aux_segment_bytes(aux: torch.cuda.Stream) -> int:
    """Bytes of ordinary allocator segments cached for the auxiliary stream."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
        and segment["stream"] == aux.cuda_stream
    )


def _check_case(moe, monkeypatch, case: int, counts: list[int], rank: int) -> int:
    """Check one batch shape; returns the replays checked on this rank."""
    from tokenspeed.runtime.execution import forward_step
    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    device = torch.device("cuda", torch.cuda.current_device())
    rows = counts[rank]
    args = (sum(counts), max(counts))
    inputs = _inputs(rows, rank, case, device)
    fork = moe.stream_fork
    aux = fork.aux_stream
    serial = StreamFork(None)

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        return moe(hidden_states, None, *args)

    # The stream each shared-expert call is issued on.
    shared_streams = []
    hook = moe.shared_experts.register_forward_pre_hook(
        lambda _module, _args: shared_streams.append(torch.cuda.current_stream())
    )

    # Eager: one stream (the reference) and the fork must give the same bits.
    expected = []
    for hidden_states in inputs:
        moe.stream_fork = serial
        expected.append(forward(hidden_states))
        moe.stream_fork = fork
        shared_streams.clear()
        forked = forward(hidden_states)
        assert shared_streams == ([aux] if rows else [])
        assert forked.shape == (rows, _HIDDEN)
        assert torch.equal(forked, expected[-1]), f"case {case}: eager fork differs"
        del forked
    assert all(torch.isfinite(output).all() for output in expected)

    # The eager fork allocated on the auxiliary stream; drained and emptied,
    # as a memory release does, it keeps no ordinary segment there.
    torch.cuda.synchronize()
    dist.barrier()
    cached = _aux_segment_bytes(aux)
    if rows:
        assert cached > 0
    gc.collect()
    torch.cuda.empty_cache()
    assert _aux_segment_bytes(aux) == 0

    static = torch.empty_like(inputs[0])
    static.copy_(inputs[0])
    graph = torch.cuda.CUDAGraph()
    monkeypatch.setattr(forward_step, "_is_capture_mode", True)
    shared_streams.clear()
    with torch.cuda.graph(graph):
        output = forward(static)
    monkeypatch.setattr(forward_step, "_is_capture_mode", False)
    hook.remove()
    # The captured graph holds the fork: the shared expert is on aux.
    assert shared_streams == [aux]

    # Count wrong rows on the device so every replay is checked without a
    # host synchronization between replays.
    wrong_rows = torch.zeros((), dtype=torch.int64, device=device)
    start = time.perf_counter()
    for replay in range(_REPLAYS):
        index = replay % _INPUT_SETS
        static.copy_(inputs[index])
        graph.replay()
        wrong_rows += (output != expected[index]).any(dim=-1).sum()
        if replay % 100 == 99:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    print(
        f"rank {rank} case {case} rows {counts}: {_REPLAYS} replays in "
        f"{seconds:.2f} s, {int(wrong_rows)} wrong rows; eager aux-stream "
        f"segments {cached} bytes, 0 after empty_cache"
    )
    assert int(wrong_rows) == 0, f"case {case}: {int(wrong_rows)} wrong rows"
    dist.barrier()
    del graph, output
    return _REPLAYS


@pytest.mark.skipif(
    _WORLD_SIZE != 4
    or not torch.cuda.is_available()
    or not current_platform().is_cdna4,
    reason="requires torchrun with four gfx950 GPUs",
)
def test_petit_shared_expert_fork_replays_match_one_stream(monkeypatch):
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.moe import utils as moe_utils
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41MoE
    from tokenspeed.runtime.utils.env import global_server_args_dict

    faulthandler.dump_traceback_later(_TIMEOUT_S, exit=True)
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    mapping = _mapping(int(os.environ["RANK"]))
    process_group_manager.init_distributed(
        mapping, backend="nccl", timeout=300, device_id=device
    )
    process_group_manager.init_process_group(mapping.moe.ep_group)
    try:
        monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
        # The workspace holds the largest per-rank batch of a server with
        # these limits.
        for key, value in (
            ("chunked_prefill_size", 1024),
            ("max_prefill_tokens", 1024),
            ("max_num_seqs", 64),
            ("speculative_algorithm", None),
            ("speculative_num_draft_tokens", None),
        ):
            monkeypatch.setitem(global_server_args_dict, key, value)
        monkeypatch.setattr(
            moe_utils, "ALL2ALL_BACKEND", moe_utils.All2AllBackend.GLUON_PETIT
        )
        monkeypatch.setattr(moe_utils, "MOE_BACKEND", moe_utils.MoeBackend.GLUON_PETIT)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                moe = DeepseekV41MoE(
                    _config(),
                    mapping,
                    _quant(),
                    3,
                    "model.layers.3.ffn",
                    torch.cuda.Stream(),
                )
        finally:
            torch.set_default_dtype(default_dtype)
        assert moe.use_gluon_petit and moe.stream_fork.aux_stream is not None
        _load_weights(moe, mapping.rank)
        replays = sum(
            _check_case(moe, monkeypatch, case, counts, mapping.rank)
            for case, counts in enumerate(_COUNTS)
        )
        assert replays == len(_COUNTS) * _REPLAYS
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()
