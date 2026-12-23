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

"""Online EPLB's routing launch before Gluon Petit, on one gfx950 GPU.

``dispatch_topk_ids_eplb`` runs MegaMoE's routing-only staging kernel to map
logical ids to the live placement's slots by the per-row hash and count the
recorded routes: the EPLB cases of the NVIDIA staging test
(``test_deep_gemm_mega_moe_stage.py``) at DeepSeek V4.1 Flash's geometry,
against the tensor-op form.
"""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("gfx950 GPU required", allow_module_level=True)

from tokenspeed_kernel.ops.moe import (  # noqa: E402
    EplbDispatch,
    dispatch_topk_ids_eplb,
    warmup_dispatch_topk_ids_eplb,
)
from tokenspeed_kernel.ops.moe._deep_gemm.mega_moe_stage import (  # noqa: E402
    _stage_mxfp4_mega_moe_inputs_kernel,
)

_EXPERTS = 384
_TOP_K = 6


def _tables(slots: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A seeded placement of 384 experts on ``slots`` slots, as replica tables.

    Padded to the fixed width ``slots - 384 + 1`` (as the placement's tables
    are), so a switch rewrites them in place.
    """
    generator = torch.Generator().manual_seed(seed)
    extra = torch.randint(0, _EXPERTS, (slots - _EXPERTS,), generator=generator)
    slot_experts = torch.cat((torch.arange(_EXPERTS), extra))
    slot_experts = slot_experts[torch.randperm(slots, generator=generator)]
    replicas = torch.full((_EXPERTS, slots - _EXPERTS + 1), -1, dtype=torch.int32)
    counts = torch.zeros(_EXPERTS, dtype=torch.int32)
    for slot, expert in enumerate(slot_experts.tolist()):
        replicas[expert, counts[expert]] = slot
        counts[expert] += 1
    return replicas.cuda(), counts.cuda()


def _routes(tokens: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand(tokens, _EXPERTS, generator=generator)
    return scores.topk(_TOP_K, dim=1).indices.to(dtype).cuda()


@pytest.mark.parametrize("slots", [384, 416])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("tokens", [1, 63, 64, 511, 512, 1000])
def test_launch_matches_the_tensor_ops(slots, dtype, tokens):
    replicas, counts = _tables(slots, slots)
    for source_rank in (0, 5):
        ids = _routes(tokens, tokens + source_rank, dtype)
        weights = torch.rand(tokens, _TOP_K, device="cuda")
        weights_before = weights.clone()
        record = torch.rand(tokens + 3, device="cuda") < 0.75
        launched = torch.zeros(slots, dtype=torch.int64, device="cuda")
        reference = torch.zeros_like(launched)
        got = dispatch_topk_ids_eplb(
            ids,
            weights,
            EplbDispatch(replicas, counts, launched, None, source_rank),
            record,
        )
        want = dispatch_topk_ids_eplb(
            ids,
            weights,
            EplbDispatch(replicas, counts, reference, None, source_rank),
            record,
            tensor_ops=True,
        )
        assert got.dtype == dtype
        assert torch.equal(got, want)
        assert torch.equal(launched, reference)
        assert int(launched.sum()) == int(record[:tokens].sum()) * _TOP_K
        # The launch rewrites the weights with their own values.
        assert torch.equal(weights, weights_before)


@pytest.mark.parametrize("windowed", [False, True])
def test_replay_reads_switched_tables_and_the_recording_gate(windowed):
    """A captured launch maps by the tables and gate as they are at replay."""
    tokens = 96
    replicas, counts = _tables(416, 1)
    ids = _routes(tokens, 2, torch.int32)
    weights = torch.rand(tokens, _TOP_K, device="cuda")
    load = torch.zeros(416, dtype=torch.int64, device="cuda")
    enabled = torch.tensor(False, device="cuda") if windowed else None
    record = torch.ones(tokens, dtype=torch.bool, device="cuda")
    dispatch = EplbDispatch(replicas, counts, load, enabled, 3)
    dispatch_topk_ids_eplb(ids, weights, dispatch, record)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dispatch_topk_ids_eplb(ids, weights, dispatch, record)
    for step, gate in ((0, False), (1, True), (2, True)):
        new_replicas, new_counts = _tables(416, 10 + step)
        replicas.copy_(new_replicas)
        counts.copy_(new_counts)
        record.copy_(torch.arange(tokens, device="cuda") % (step + 2) != 0)
        if enabled is not None:
            enabled.fill_(gate)
        load.fill_(2**33)
        graph.replay()
        reference = torch.zeros_like(load)
        want = dispatch_topk_ids_eplb(
            ids,
            weights,
            EplbDispatch(replicas, counts, reference, None, 3),
            record,
            tensor_ops=True,
        )
        assert torch.equal(captured, want)
        counted = not windowed or gate
        assert torch.equal(load - 2**33, reference * int(counted))


def test_token_counts_do_not_recompile_after_warmup():
    replicas, counts = _tables(416, 7)
    load = torch.zeros(416, dtype=torch.int64, device="cuda")
    dispatch = EplbDispatch(replicas, counts, load, None, 0)
    warmup_dispatch_topk_ids_eplb(dispatch, _TOP_K)
    assert int(load.sum()) == 0
    record = torch.ones(2048, dtype=torch.bool, device="cuda")
    with assert_no_triton_compile(_stage_mxfp4_mega_moe_inputs_kernel):
        for dtype in (torch.int32, torch.int64):
            ids = _routes(2048, 3, dtype)
            # A transposed router output: its strides follow the batch size.
            ids_t = ids.T.contiguous().T
            weights = torch.rand(2048, _TOP_K, device="cuda")
            for tokens in (2, 17, 63, 65, 200, 511, 513, 1023, 1025, 2048):
                dispatch_topk_ids_eplb(ids[:tokens], weights[:tokens], dispatch, record)
                dispatch_topk_ids_eplb(
                    ids_t[:tokens], weights[:tokens], dispatch, record
                )
