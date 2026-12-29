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

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.base import BaseDrafter
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import (
    DecodeLadderArgs,
    ForwardStepRunner,
    get_batch_sizes_to_capture,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.types import DpForwardMetadata


def test_drafter_refuses_an_unsupported_local_graph_scope():
    drafter = BaseDrafter(spec_num_tokens=6)
    drafter.configure_decode_graph_scope(local=False)
    with pytest.raises(ValueError, match="enable-dp-local-cuda-graph"):
        drafter.configure_decode_graph_scope(local=True)
    assert not drafter.dp_local_graph


def test_local_graph_rejects_global_moe_counts_at_startup():
    with pytest.raises(ValueError, match="peer graph capacities"):
        ForwardStepRunner(
            None,
            None,
            None,
            None,
            SimpleNamespace(enable_dp_local_cuda_graph=True),
            moe_source_rows=(object(),),
        )


def _runner(
    *,
    local: bool,
    capture_bs: list[int],
    disable_padding: bool = False,
    verify_width: int = 1,
):
    # Avoid constructing model/cache/GPU resources; exercise the real routing
    # methods with the runner state those methods read.
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.disable = False
    runner.dp_size = 4
    runner.disable_padding = disable_padding
    runner.dp_local_graph = local
    runner.capture_bs = capture_bs
    runner.max_capture_bs = max(capture_bs)
    runner.graphs = {("default", bs) for bs in capture_bs}
    runner.max_tokens_per_req = verify_width
    return runner


def _context(
    local_bs: int,
    global_bs: list[int],
    *,
    all_decode_or_idle: bool = True,
    verify_width: int = 1,
) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=local_bs,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, local_bs, verify_width),
        input_num_tokens=local_bs * verify_width,
        forward_mode=ForwardMode.DECODE,
        global_num_tokens=[bs * verify_width for bs in global_bs],
        all_decode_or_idle=all_decode_or_idle,
    )


def test_global_graph_padding_uses_max_dp_batch_for_every_rank():
    runner = _runner(local=False, capture_bs=[1, 2, 4, 8])
    global_bs = [8, 5, 2, 0]

    for local_bs in global_bs:
        ctx = _context(local_bs, global_bs)
        assert runner.can_run(local_bs, ctx)
        assert runner.padded_bs(local_bs, ctx) == 8


@pytest.mark.parametrize("local_bs,expected", [(8, 8), (5, 8), (2, 2), (0, 1)])
@pytest.mark.parametrize("verify_width", [1, 6])
def test_local_graph_padding_rounds_up_each_rank_and_idle_uses_smallest(
    local_bs, expected, verify_width
):
    runner = _runner(local=True, capture_bs=[1, 2, 4, 8], verify_width=verify_width)
    ctx = _context(local_bs, [8, 5, 2, 0], verify_width=verify_width)

    assert runner.can_run(local_bs, ctx)
    assert runner.padded_bs(local_bs, ctx) == expected


def test_mixed_step_and_global_batch_over_ladder_force_the_whole_group_eager():
    runner = _runner(local=True, capture_bs=[1, 2, 4, 8])

    mixed_ctx = _context(2, [8, 5, 2, 0], all_decode_or_idle=False)
    assert not runner.can_run(2, mixed_ctx)

    oversized_ctx = _context(9, [8, 5, 9, 0])
    assert not runner.can_run(9, oversized_ctx)


@pytest.mark.parametrize("disable_padding", [False, True])
def test_idle_respects_the_smallest_explicit_capture_bucket(disable_padding):
    sizes = get_batch_sizes_to_capture(
        DecodeLadderArgs(
            cudagraph_capture_sizes=[4, 8],
            max_num_seqs=32,
            data_parallel_size=4,
            disable_cuda_graph_padding=disable_padding,
            max_cudagraph_capture_size=8,
        )
    )
    runner = _runner(
        local=True, capture_bs=sizes, disable_padding=disable_padding, verify_width=6
    )
    ctx = _context(0, [8, 0, 0, 0], verify_width=6)

    assert sizes == [4, 8]
    assert runner.can_run(0, ctx)
    assert runner.padded_bs(0, ctx) == 4


def test_disable_padding_requires_every_nonzero_peer_graph_to_be_captured():
    runner = _runner(local=True, capture_bs=[1, 2], disable_padding=True)
    global_bs = [4, 2, 0, 0]

    for local_bs in global_bs:
        assert not runner.can_run(local_bs, _context(local_bs, global_bs))


@pytest.mark.parametrize("capacity,minimum", [(71, 24), (78, 25)])
def test_dep8_decode_graph_ties_and_prompt_peer(capacity, minimum):
    runner = _runner(local=False, capture_bs=list(range(1, 161)), verify_width=6)
    runner.dp_size = 8
    counts = [capacity, minimum, capacity - 1, 0, minimum + 1, 53, capacity, 46]
    for local_bs in counts:
        ctx = _context(local_bs, counts, verify_width=6)
        assert runner.can_run(local_bs, ctx)
        assert runner.padded_bs(local_bs, ctx) * 6 == capacity * 6

    # Even a short prompt within the ladder must prevent replay.
    for prompt in (48, 30886):
        peer = _context(capacity, counts, verify_width=6)
        sizes, tokens = counts.copy(), peer.global_num_tokens.copy()
        sizes[3], tokens[3] = 1, prompt
        peer.apply_dp_metadata(
            DpForwardMetadata.from_ranks(
                global_num_tokens=tokens,
                global_batch_size=sizes,
                global_num_extends=[0, 0, 0, 1, 0, 0, 0, 0],
                need_idle_forward=False,
                prompt_logprob_ranks=frozenset(),
            ),
            required=True,
        )
        assert peer.forward_mode.is_decode() and peer.input_num_tokens == capacity * 6
        assert not peer.all_decode_or_idle
        assert not runner.can_run(capacity, peer)
    runner.disable = True
    assert not runner.can_run(capacity, _context(capacity, counts, verify_width=6))


@pytest.mark.parametrize("local", [False, True])
def test_dep8_grouped_projection_capture(monkeypatch, local):
    """Run the runner's warmups and recording through the model to the JIT boundary."""
    from contextlib import nullcontext
    from dataclasses import replace

    import torch
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("gfx950 grouped projection")

    from tokenspeed_kernel.ops.gemm import gluon
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, dep8_regions

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution import forward_step
    from tokenspeed.runtime.models.deepseek_v41 import (
        DeepseekV41Attention,
        DeepseekV41AttentionBackend,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    class Graph:
        def pool(self):
            return None

    class Device:
        def __getitem__(self, grid):
            return lambda *args, **kw: chunks.append(kw["SCALE_CHUNK"])

    monkeypatch.setattr(forward_step, "global_graph_memory_pool", None)
    monkeypatch.setattr(torch.cpu, "CUDAGraph", Graph, raising=False)
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(gluon, "zeroed_state", torch.zeros)
    monkeypatch.setattr(dep8_regions, "GROUPED_SCALE_FORCED", None)
    monkeypatch.setattr(decode, "gluon_mm_mxfp8_decode_gfx950", Device())
    runner = _runner(local=local, capture_bs=[71, 78], verify_width=6)
    runner.dp_size = runner.world_size = 8
    runner.device = "cpu"
    runner.device_module = torch.cpu
    runner.stream = torch.cpu.Stream()
    runner.memory_saver_adapter = TorchMemorySaverAdapter.create(False, device="cpu")
    runner._capture_barrier = lambda: None
    runner._init_capture_metadata = lambda *a, **kw: None
    runner.deepep_adapter = forward_step.DeepEPCudaGraphRunnerAdapter()
    runner.vocab_size = 32
    runner.grammar_backend = "none"
    runner.capturable_grammar = runner.eager_grammar_buffers = None
    runner.runtime_states = runner.drafter = runner.draft_overlap = None
    runner.sampling_backend = runner.token_to_kv_pool = None
    runner._graph_debug = False
    runner.input_buffers = SimpleNamespace(
        req_pool_indices_buf=torch.zeros(78, dtype=torch.int32),
        seq_lens_buf=torch.zeros(78, dtype=torch.int32),
    )
    backend = runner.attn_backend = object.__new__(DeepseekV41AttentionBackend)
    backend.swa_format = "swa_e4m3"
    layer = DeepseekV41Attention.__new__(DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer.mapping = Mapping(rank=0, world_size=8, attn_dp_size=8, moe_ep_size=8)
    layer.n_local_heads, layer.n_local_groups, layer.head_dim = 64, 8, 512
    layer.wo_a = torch.nn.Linear(1, 1)
    layer.wo_a_decode_weight = torch.empty((8192, 4096), dtype=torch.float8_e4m3fn)
    layer.wo_a_decode_scales = torch.empty((8192, 128), dtype=torch.uint8)
    layer.wo_b = lambda x, scale, out: (x, None)
    codes = torch.empty((468, 64, 512), dtype=torch.float8_e4m3fn)
    scales = torch.empty((468, 1024), dtype=torch.uint8)
    chunks = []
    contexts = []

    def project(ctx):
        m = ctx.input_num_tokens
        return layer._project_output_mxfp8(codes[:m], scales[:m], True, decode_ctx=ctx)

    def forward(*, bs, ctx, sampling_info):
        contexts.append(ctx)
        return (project(ctx),)

    runner._forward_func = forward
    for bs in runner.capture_bs:
        plan = forward_step.DecodeGraphCapturePlan(bs, "default", "default", bs * 6)
        runner._capture_one(plan, observer=nullcontext())
        assert chunks == [4 if bs == 78 and not local else 1] * 5
        chunks.clear()

    ctx = contexts[-1]
    for other in (
        replace(ctx, global_decode_graph_rows=None),
        replace(ctx, all_decode_or_idle=False),
        replace(ctx, forward_mode=ForwardMode.MIXED),
        replace(ctx, attn_backend=None),
        replace(ctx, output_layout=ForwardOutputLayout(0, 0, 156, 3), bs=156),
        replace(ctx, decode_query_indptr=torch.empty(79, dtype=torch.int32)),
    ):
        project(other)
        assert chunks.pop() == 1
    runner.warmup_decode_path((78,), graph_phase=True)
    assert chunks.pop() == 1
    backend.swa_format = "swa"
    project(ctx)
    assert chunks.pop() == 1
    backend.swa_format = "swa_e4m3"
    layer.mapping = Mapping(rank=0, world_size=8, attn_dp_size=8, moe_ep_size=4)
    project(ctx)
    assert chunks.pop() == 1
