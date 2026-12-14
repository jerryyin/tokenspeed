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

"""DeepSeek V4.1 serves a static expert placement under Gluon Petit.

Device-free: the admission matrix of ``check_v41_expert_placement`` and the
routes Petit receives under a permutation and under the trivial placement
load recording builds (the router's logical ids mapped to the placement's
slots by ``static_dispatch``, and counted).
"""

from __future__ import annotations

from test.runtime.moe.test_expert_location_updater import _placement
from test.runtime.test_deepseek_v41_model import _fake_moe_topk, _router_moe
from types import SimpleNamespace

import pytest
import torch

from tokenspeed_kernel.ops.moe import dispatch_topk_ids_hashed, replica_hash_salt

from tokenspeed.runtime.layers.moe.topk import ExpertLocationDispatchInfo
from tokenspeed.runtime.models import deepseek_v41 as v41
from tokenspeed.runtime.models import deepseek_v41_moe as v4
from tokenspeed.runtime.utils.cuda_stream import StreamFork

_ADMIT = dict(
    mega_moe=False,
    gluon_petit=True,
    attention_tp_size=1,
    ep_dispatch_algorithm="static",
    enable_eplb=False,
    num_routed_experts=384,
    ep_size=8,
)


def _geometry(physical=384, logical=384, ep_size=8):
    return SimpleNamespace(
        num_physical_experts=physical, num_logical_experts=logical, ep_size=ep_size
    )


@pytest.mark.parametrize(
    "placement,overrides,error",
    [
        # Gluon Petit: a permutation (the trivial one included) under static
        # dispatch at attention TP1.
        (_geometry(), {}, None),
        (_geometry(), {"enable_eplb": True}, "online EPLB"),
        (_geometry(physical=392), {}, "permutation of the routed experts only"),
        # Redundant experts: 416 slots (32 replicas, 52 a rank) at EP8 only,
        # the replicated geometry Petit registers.
        (_geometry(physical=416), {}, None),
        (_geometry(physical=392), {}, "or 416 slots with redundant experts"),
        (_geometry(physical=448), {}, "448 slots have no Petit solution"),
        (
            _geometry(physical=416, ep_size=4),
            {"ep_size": 4},
            "permutation of the routed experts only \\(96 slots per rank\\); 416",
        ),
        (
            _geometry(physical=160, logical=128),
            {"num_routed_experts": 128},
            "permutation of the routed experts only \\(16 slots per rank\\); 160",
        ),
        (_geometry(physical=416), {"enable_eplb": True}, "online EPLB"),
        (_geometry(), {"attention_tp_size": 2}, "attention TP1"),
        (_geometry(), {"ep_dispatch_algorithm": "dynamic"}, "static replica"),
        (_geometry(), {"ep_dispatch_algorithm": None}, "static replica"),
        (_geometry(logical=256), {}, "routed expert geometry"),
        (_geometry(ep_size=4), {}, "routed expert geometry"),
        # MegaMoE keeps every placement upstream serves: replicas, online EPLB.
        (_geometry(), {"gluon_petit": False, "mega_moe": True}, None),
        (_geometry(physical=392), {"gluon_petit": False, "mega_moe": True}, None),
        (
            _geometry(physical=392),
            {"gluon_petit": False, "mega_moe": True, "enable_eplb": True},
            None,
        ),
        (
            _geometry(),
            {"gluon_petit": False, "mega_moe": True, "attention_tp_size": 2},
            "attention TP1",
        ),
        # Any other backend is refused, as before.
        (_geometry(), {"gluon_petit": False}, "requires MegaMoE or Gluon Petit"),
    ],
)
def test_v41_expert_placement_admission(placement, overrides, error):
    """Verify which backends and placements a V4.1 MoE layer admits."""
    kwargs = _ADMIT | overrides
    if error is None:
        v4.check_v41_expert_placement(placement, **kwargs)
    else:
        with pytest.raises(ValueError, match=error):
            v4.check_v41_expert_placement(placement, **kwargs)


def _petit_moe(monkeypatch, physical_to_logical, ep_rank=0, layer_index=0):
    """A V4.1 MoE layer on Gluon Petit (recorded experts) under a static placement."""
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk([]))
    monkeypatch.setattr(v4, "moe_topk", _fake_moe_topk([]))
    moe = _router_moe()
    moe.use_mega_moe = False
    moe.use_gluon_petit = True
    moe.shared_expert_fused = False
    moe.shared_experts = None
    moe.stream_fork = StreamFork(None)
    moe.experts.supports_deferred_cuda_finalize = False
    moe.experts.overlaps_shared_experts = False
    nodes = (0,) * (physical_to_logical.shape[1] // 2)
    placed = _placement(physical_to_logical, ep_rank, nodes, local_rows=True)
    placed.reserve_load_rows(16)
    moe.static_dispatch = ExpertLocationDispatchInfo.init_new(
        layer_id=0,
        ep_dispatch_algorithm="static",
        expert_location_metadata=placed,
        all_to_all_ep=True,
    )
    moe.replica_dispatch = v4.petit_replica_dispatch(
        moe.static_dispatch,
        num_routed_experts=4,
        layer_index=layer_index,
        ep_rank=ep_rank,
    )
    return moe, placed


@pytest.mark.parametrize(
    "physical_to_logical",
    [
        # A permutation over two ranks: logical 0 and 1 move to rank 1.
        torch.tensor([[2, 3, 0, 1]]),
        torch.tensor([[1, 3, 0, 2]]),
        # The trivial placement load recording builds keeps every id.
        torch.tensor([[0, 1, 2, 3]]),
    ],
)
def test_v41_petit_routes_placement_slots_and_counts_them(
    monkeypatch, physical_to_logical
):
    """Verify Petit receives the slot ids of a static placement, counted once.

    Petit takes global slot ids and owns ``E / ep_size`` contiguous slots per
    rank, so the slot holding each logical expert is the id it must see; the
    route weights stay with their routes.
    """
    moe, placed = _petit_moe(monkeypatch, physical_to_logical)
    rows = 3
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    moe.forward_normal(x, None, rows, rows)

    ((experts_kwargs),) = moe.experts.calls
    topk = experts_kwargs["topk_output"]
    logical = torch.arange(rows * 2).view(rows, 2) % 4
    slot_of = torch.empty(4, dtype=torch.long)
    slot_of[physical_to_logical[0]] = torch.arange(4)
    assert torch.equal(topk.topk_ids.long(), slot_of[logical])
    assert topk.topk_ids.dtype == torch.int32
    assert torch.equal(topk.topk_weights, torch.full((rows, 2), 0.5))
    assert experts_kwargs["routing_prepared"] is None
    # Each slot's routes were counted once, at the slot the route went to.
    assert torch.equal(
        placed.physical_load[0], torch.bincount(slot_of[logical].flatten(), minlength=4)
    )
    # The rank that owns the slot holds that logical expert's weights.
    for rank in range(2):
        held = placed.local_slot_logical_experts(0, rank)
        assert held == physical_to_logical[0, 2 * rank : 2 * rank + 2].tolist()


def test_v41_petit_padded_rows_are_not_counted(monkeypatch):
    """Verify a padded replay's filler rows reach Petit but not the counters."""
    moe, placed = _petit_moe(monkeypatch, torch.tensor([[2, 3, 0, 1]]))
    rows = 4
    with placed.load_rows.local_replay(rows, 1):
        moe.forward_normal(
            torch.randn(rows, 256, dtype=torch.bfloat16), None, rows, rows
        )
    # Row 0 routes to logical (0, 1), which sit in slots (2, 3).
    assert placed.physical_load[0].tolist() == [0, 0, 1, 1]


def test_v41_petit_routes_a_permutation_through_the_static_map_only(monkeypatch):
    """A permutation keeps the static map: no per-route replica choice."""
    moe, _ = _petit_moe(monkeypatch, torch.tensor([[2, 3, 0, 1]]))
    assert moe.replica_dispatch is None


@pytest.mark.parametrize("ep_rank", [0, 2])
def test_v41_petit_spreads_a_replicated_experts_routes_per_route(monkeypatch, ep_rank):
    """Verify Petit receives a replica slot per route under redundant experts.

    Three ranks of two slots: rank 0 holds logical (0, 1), rank 1 (0, 2),
    rank 2 (1, 3), so logical 0 has two replicas (slots 0 and 2, ranks 0 and
    1) and logical 1 two (slots 1 and 4, ranks 0 and 2). The static map would send every route of a source rank
    to one replica (its own, else the node's first); each route instead
    takes the replica of vLLM's hash of its flat index, salted by the layer
    and the source rank, and is counted once at that slot. The route weights
    stay with their routes.
    """
    physical_to_logical = torch.tensor([[0, 1, 0, 2, 1, 3]])
    moe, placed = _petit_moe(
        monkeypatch, physical_to_logical, ep_rank=ep_rank, layer_index=5
    )
    dispatch, salt = moe.replica_dispatch
    assert salt == replica_hash_salt(5, ep_rank)
    rows = 16
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    moe.forward_normal(x, None, rows, rows)

    ((experts_kwargs),) = moe.experts.calls
    topk = experts_kwargs["topk_output"]
    # _fake_moe_topk routes row r to logical (2r, 2r + 1) mod 4.
    logical = torch.arange(rows * 2).view(rows, 2) % 4
    slots = topk.topk_ids.long()
    assert topk.topk_ids.dtype == torch.int32
    # Every route lands on a slot holding its logical expert ...
    assert torch.equal(physical_to_logical[0][slots], logical)
    # ... the one vLLM's per-route hash picks for this layer and rank.
    expected = dispatch_topk_ids_hashed(logical.to(torch.int32), dispatch, salt)
    assert torch.equal(slots, expected.long())
    # Both replicas of logical 0 and of logical 1 take routes.
    assert set(slots[logical == 0].tolist()) == {0, 2}
    assert set(slots[logical == 1].tolist()) == {1, 4}
    assert torch.equal(topk.topk_weights, torch.full((rows, 2), 0.5))
    assert experts_kwargs["routing_prepared"] is None
    assert torch.equal(
        placed.physical_load[0], torch.bincount(slots.flatten(), minlength=6)
    )
    # Each rank's loader fills its slots, replicas included.
    assert [placed.local_slot_logical_experts(0, r) for r in range(3)] == [
        [0, 1],
        [0, 2],
        [1, 3],
    ]
