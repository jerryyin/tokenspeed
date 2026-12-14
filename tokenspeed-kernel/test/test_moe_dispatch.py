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

"""Expert placement dispatch tables: the token-pure replica choice."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe import (
    ExpertDispatch,
    dispatch_topk_ids,
    dispatch_topk_ids_hashed,
    replica_hash_salt,
)


def _dispatch() -> ExpertDispatch:
    # Three logical experts: 0 on slots 0 and 3, 1 on slot 1, 2 on 2, 4, 5.
    return ExpertDispatch(
        replicas=torch.tensor([[0, 3, -1], [1, -1, -1], [2, 4, 5]], dtype=torch.int32),
        num_replicas=torch.tensor([2, 1, 3], dtype=torch.int32),
    )


def test_replica_is_a_pure_function_of_row_and_route_rank():
    dispatch = _dispatch()
    assert dispatch.max_replicas == 3
    ids = torch.tensor([[2, 0], [2, 0], [2, 1]], dtype=torch.int64)
    physical = dispatch_topk_ids(ids, dispatch)
    # Row r, route rank k picks replicas[logical, (r + k) % count].
    assert physical.tolist() == [[2, 3], [4, 0], [5, 1]]
    assert physical.dtype == torch.int64
    # Every rank running the same routing over the same rows agrees.
    assert torch.equal(physical, dispatch_topk_ids(ids, dispatch))


def test_dispatch_tables_are_validated():
    good = _dispatch()
    with pytest.raises(ValueError, match="int32"):
        ExpertDispatch(good.replicas.long(), good.num_replicas)
    with pytest.raises(ValueError, match="num_replicas"):
        ExpertDispatch(good.replicas, good.num_replicas[:2])
    with pytest.raises(ValueError, match="contiguous"):
        ExpertDispatch(good.replicas.t().contiguous().t(), good.num_replicas)


def _eplb(source_rank=0, enabled=None, slots=6):
    from tokenspeed_kernel.ops.moe import EplbDispatch

    base = _dispatch()
    return EplbDispatch(
        base.replicas,
        base.num_replicas,
        torch.zeros(slots, dtype=torch.int64),
        enabled,
        source_rank,
    )


@pytest.mark.parametrize("source_rank", [0, 3])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_eplb_replica_is_megamoes_row_hash_counted_at_its_slot(source_rank, dtype):
    from tokenspeed_kernel.ops.moe import dispatch_topk_ids_eplb

    dispatch = _eplb(source_rank)
    ids = torch.tensor([[2, 0], [2, 0], [2, 1], [0, 2]], dtype=dtype)
    record = torch.tensor([True, True, False, True, True])
    physical = dispatch_topk_ids_eplb(ids, torch.ones(4, 2), dispatch, record)
    assert physical.dtype == dtype
    expected = [
        [
            int(dispatch.replicas[e, ((t + source_rank) * 2654435769) % 2**32 % c])
            for e, c in ((int(e), int(dispatch.num_replicas[e])) for e in row)
        ]
        for t, row in enumerate(ids)
    ]
    assert physical.tolist() == expected
    counted = physical[record[:4]].flatten()
    assert torch.equal(dispatch.physical_load, torch.bincount(counted, minlength=6))


def test_eplb_ids_out_of_range_route_nowhere_and_negatives_wrap():
    from tokenspeed_kernel.ops.moe import dispatch_topk_ids_eplb

    dispatch = _eplb()
    ids = torch.tensor([[3, -1], [-4, 1]])
    physical = dispatch_topk_ids_eplb(
        ids, torch.ones(2, 2), dispatch, torch.ones(2, dtype=torch.bool)
    )
    # -1 is logical 2 (as tensor indexing and the staging kernel read it).
    assert physical[:, 0].tolist() == [-1, -1]
    assert int(physical[0, 1]) in (2, 4, 5) and int(physical[1, 1]) == 1
    assert int(dispatch.physical_load.sum()) == 2


def test_eplb_recording_gate_and_source_ranks_spread_a_hot_expert():
    from tokenspeed_kernel.ops.moe import EplbDispatch, dispatch_topk_ids_eplb

    gate = torch.tensor(False)
    dispatch = _eplb(enabled=gate)
    ids = torch.zeros(1, 1, dtype=torch.int32)
    live = torch.ones(1, dtype=torch.bool)
    dispatch_topk_ids_eplb(ids, torch.ones(1, 1), dispatch, live)
    assert int(dispatch.physical_load.sum()) == 0
    gate.fill_(True)
    dispatch_topk_ids_eplb(ids, torch.ones(1, 1), dispatch, live)
    assert int(dispatch.physical_load.sum()) == 1
    # One row per source rank on a four-replica expert: the rank offset
    # spreads row 0 of every rank evenly (MegaMoE's staging test).
    replicas = torch.arange(4, dtype=torch.int32)[None, :]
    counts = torch.tensor([4], dtype=torch.int32)
    load = torch.zeros(4, dtype=torch.int64)
    for rank in range(8):
        dispatch_topk_ids_eplb(
            ids,
            torch.ones(1, 1),
            EplbDispatch(replicas, counts, load, None, rank),
            live,
        )
    assert load.tolist() == [2, 2, 2, 2]


# vLLM's replica choice as served (image deepseek-v41-flash-8a13616,
# vllm/models/deepseek_v41/amd/akr_eplb.py: hash32 148-153, the salt 178,
# remap_reference 225-235): route i = token * top_k + k of layer L on source
# rank R takes column (hash32(i, salt(L, R)) >> 8) % count. These columns
# were computed with that file's own hash32 for i = 0..11.
_VLLM_COLUMNS = {
    (0, 0): (668265263, [0, 0, 1, 2, 2, 0, 2, 1, 2, 2, 1, 2]),
    (10, 3): (3888319358, [1, 2, 1, 2, 1, 2, 1, 0, 0, 2, 2, 2]),
    (39, 7): (3954900583, [1, 1, 0, 2, 2, 1, 1, 2, 2, 0, 0, 0]),
}


@pytest.mark.parametrize("layer,rank", sorted(_VLLM_COLUMNS))
def test_hashed_replica_choice_is_vllms(layer, rank):
    salt, columns = _VLLM_COLUMNS[(layer, rank)]
    assert replica_hash_salt(layer, rank) == salt
    dispatch = _dispatch()
    # Logical expert 2 everywhere (three replicas: slots 2, 4, 5), 6 rows x 2.
    ids = torch.full((6, 2), 2, dtype=torch.int32)
    physical = dispatch_topk_ids_hashed(ids, dispatch, salt)
    assert physical.dtype == torch.int32
    assert physical.flatten().tolist() == [(2, 4, 5)[c] for c in columns]
    # Deterministic, and a function of the route's flat index only.
    assert torch.equal(physical, dispatch_topk_ids_hashed(ids, dispatch, salt))


def test_hashed_replica_choice_keeps_single_replicas_and_clamps_filler_ids():
    dispatch = _dispatch()
    ids = torch.tensor([[1, 1], [-1, 3], [7, 1]], dtype=torch.int64)
    physical = dispatch_topk_ids_hashed(ids, dispatch, replica_hash_salt(4, 2))
    # Logical 1 has one replica (slot 1); -1 clamps to logical 0 and 3 and 7
    # to logical 2, so a filler row still reads a real slot.
    assert physical[0].tolist() == [1, 1] and physical[2, 1].item() == 1
    assert physical[1, 0].item() in (0, 3)
    assert physical[1, 1].item() in (2, 4, 5) and physical[2, 0].item() in (2, 4, 5)
    single = ExpertDispatch(
        replicas=torch.tensor([[2], [0], [1]], dtype=torch.int32),
        num_replicas=torch.ones(3, dtype=torch.int32),
    )
    perm = torch.tensor([[0, 1], [2, 0]], dtype=torch.int32)
    assert dispatch_topk_ids_hashed(perm, single, 123).tolist() == [[2, 0], [1, 2]]


def test_hashed_replica_choice_spreads_a_hot_experts_routes_evenly():
    """Every route of a 8,192-row step on one hot expert of each replica count:
    each replica takes its 1/count share within 5 % of it, on every source rank."""
    for count in range(2, 9):
        replicas = torch.full((1, 8), -1, dtype=torch.int32)
        replicas[0, :count] = torch.arange(count, dtype=torch.int32) * 52
        dispatch = ExpertDispatch(
            replicas=replicas, num_replicas=torch.tensor([count], dtype=torch.int32)
        )
        ids = torch.zeros((8192, 6), dtype=torch.int32)
        for rank in range(8):
            physical = dispatch_topk_ids_hashed(
                ids, dispatch, replica_hash_salt(9, rank)
            )
            share = torch.bincount(physical.flatten().long() // 52, minlength=count)
            share = share[:count].double() / ids.numel()
            assert (share - 1 / count).abs().max() < 0.05 / count, (count, rank, share)
