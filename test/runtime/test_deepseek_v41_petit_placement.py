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

"""Device-free V4.1 expert placement and routing tests.

Check static and live Petit placement, including load accounting, slot
movement and padding in the opt-in decode and mixed exchanges.
"""

from __future__ import annotations

from test.runtime.moe.test_expert_location_updater import _placement
from test.runtime.test_deepseek_v41_model import _fake_moe_topk, _router_moe
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.moe import (
    ExpertDispatch,
    dispatch_topk_ids_hashed,
    replica_hash_salt,
)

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
        # Online EPLB rebalances the permutation; the DSpark draft's 128
        # experts too (--eplb-balance-draft builds its own trivial placement).
        (_geometry(), {"enable_eplb": True}, None),
        (
            _geometry(physical=128, logical=128),
            {"enable_eplb": True, "num_routed_experts": 128},
            None,
        ),
        (_geometry(physical=392), {}, "permutation of the routed experts only"),
        (
            _geometry(physical=392),
            {"enable_eplb": True},
            "permutation of the routed experts only",
        ),
        (_geometry(), {"enable_eplb": True, "attention_tp_size": 2}, "attention TP1"),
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
        # Online EPLB rebalances the 416 slots too.
        (_geometry(physical=416), {"enable_eplb": True}, None),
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


def _bare_experts(state=None, **params):
    """A MoELayer holding only processed weights: Petit's state or parameters."""
    from tokenspeed.runtime.layers.moe.expert import MoELayer

    experts = MoELayer.__new__(MoELayer)
    torch.nn.Module.__init__(experts)
    experts._moe_backend_state = state
    for name, value in params.items():
        setattr(experts, name, value)
    return experts


def test_v41_rebalance_moves_gluon_petits_slot_tensors():
    """Verify the expert mover is handed Petit's slots, else the parameters.

    Petit's weight processing repacks the experts into its own state and
    releases the parameters, so under Petit the tensors the rebalance moves
    are the state's: gate/up codes and scales, then down codes and scales,
    one contiguous 20,889,600-byte slot per local expert of DeepSeek V4.1
    Flash. Every other backend keeps handing over its parameters.
    """
    from test.runtime.moe.test_expert_location_updater import (
        PETIT_SLOT_BYTES,
        PETIT_SLOT_SHAPES,
    )

    from tokenspeed_kernel.ops.moe.gluon import _GluonPetitState

    w13, s13, w2, s2 = (
        torch.zeros((2, *shape), dtype=torch.uint8) for shape in PETIT_SLOT_SHAPES
    )
    petit = _GluonPetitState(
        profile=None,
        w13_weight=w13,
        w2_weight=w2,
        w13_scale=s13,
        w2_scale=s2,
        w13_bias=None,
        w2_bias=None,
    )
    params = {
        name: torch.nn.Parameter(torch.zeros(2, 3), requires_grad=False)
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    }
    model = v41.DeepseekV41ForCausalLM.__new__(v41.DeepseekV41ForCausalLM)
    model.model = SimpleNamespace(
        layers=[
            SimpleNamespace(
                ffn=SimpleNamespace(layer_index=3, experts=_bare_experts(petit))
            ),
            SimpleNamespace(
                ffn=SimpleNamespace(layer_index=4, experts=_bare_experts(**params))
            ),
        ]
    )
    weights = model.routed_experts_weights_of_layer
    assert weights.keys() == {3, 4}
    assert all(a is b for a, b in zip(weights[3], (w13, s13, w2, s2), strict=True))
    assert sum(t[0].numel() * t.element_size() for t in weights[3]) == (
        PETIT_SLOT_BYTES
    )
    assert all(t[0].is_contiguous() and t.shape[0] == 2 for t in weights[3])
    expected = [params[name].data for name in params]
    assert all(
        a.data_ptr() == b.data_ptr() for a, b in zip(weights[4], expected, strict=True)
    )


def _row_hash_slots(physical_to_logical, logical, ep_rank):
    """MegaMoE's online-EPLB replica of each route: row ``t`` of rank ``r``
    takes column ``((t + r) * 2654435769) mod 2**32 mod count``."""
    slots = torch.empty_like(logical)
    for t in range(logical.shape[0]):
        for k in range(logical.shape[1]):
            replicas = [
                p
                for p, e in enumerate(physical_to_logical[0].tolist())
                if e == int(logical[t, k])
            ]
            column = ((t + ep_rank) * 2654435769) % 2**32 % len(replicas)
            slots[t, k] = replicas[column]
    return slots


def _petit_eplb_moe(monkeypatch, physical_to_logical, ep_rank=0, windowed=False):
    """A V4.1 MoE layer on Gluon Petit under online EPLB (layer 0's tables)."""
    from tokenspeed_kernel.ops.moe import EplbDispatch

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
    # A copy: an in-place placement switch rewrites the placement's map, which
    # would otherwise be the caller's (a module constant such as _REPLICATED).
    placed = _placement(
        physical_to_logical.clone(), ep_rank, nodes, local_rows=True, windowed=windowed
    )
    placed.reserve_load_rows(16)
    row_mask = placed.load_rows
    moe.eplb_routing = (
        EplbDispatch(
            placed.logical_to_all_physical_map[0],
            placed.logical_to_all_physical_map_num_valid[0],
            placed.physical_load[0],
            row_mask.recording_enabled,
            ep_rank,
        ),
        row_mask,
    )
    return moe, placed


# Three ranks of two slots: logical 0 on slots 0 and 2, logical 1 on 1 and 4.
_REPLICATED = torch.tensor([[0, 1, 0, 2, 1, 3]])


def _petit_eplb_route_hash_moe(
    monkeypatch, physical_to_logical, ep_rank=0, windowed=False, layer_index=0
):
    """``_petit_eplb_moe`` with the per-route hash a built layer holds."""
    moe, placed = _petit_eplb_moe(monkeypatch, physical_to_logical, ep_rank, windowed)
    moe.eplb_route_hash = v4.petit_eplb_route_hash(
        *moe.eplb_routing, layer_index=layer_index
    )
    return moe, placed


def _live_route_hash_slots(placed, logical, layer_index, ep_rank):
    """The per-route hash's slot of each route over the placement's live tables."""
    dispatch = ExpertDispatch(
        placed.logical_to_all_physical_map[0].clone(),
        placed.logical_to_all_physical_map_num_valid[0].clone(),
    )
    salt = replica_hash_salt(layer_index, ep_rank)
    return dispatch_topk_ids_hashed(logical.to(torch.int32), dispatch, salt).long()


def _built_eplb_layer(monkeypatch, *, petit=True, eplb=True, ep_rank=1):
    """A V4.1 MoE layer built by ``DeepseekV4MoE.__init__`` over a placement.

    The gate, top-k, experts and quantization are stand-ins (as
    ``test_deepseek_v4_config``'s construction test has them), so only the
    placement's routing is built: under ``--enable-eplb`` (``eplb``) or a
    static placement, on Gluon Petit (``petit``) or MegaMoE.
    """
    placed = _placement(_REPLICATED.clone(), ep_rank, (0, 0, 0), local_rows=True)
    placed.reserve_load_rows(16)
    backend = SimpleNamespace(
        is_mega_moe=lambda: not petit, is_gluon_petit=lambda: petit
    )
    gate = SimpleNamespace(e_score_correction_bias=None, tid2eid=None)
    monkeypatch.setattr(v4, "get_moe_backend", lambda: backend)
    monkeypatch.setattr(v4, "get_global_expert_location_metadata", lambda: placed)
    monkeypatch.setattr(v4, "check_v41_expert_placement", lambda *a, **k: None)
    monkeypatch.setattr(v4, "DeepseekV4MoEGate", lambda *a, **k: gate)
    monkeypatch.setattr(
        v4, "_deepseek_v4_routed_expert_quant_config", lambda *a: (None, False)
    )
    monkeypatch.setattr(
        v4,
        "MoELayer",
        lambda **k: SimpleNamespace(topk_weights_dtype=torch.float32, plan={}),
    )
    monkeypatch.setattr(v4, "DeepseekV4TopK", lambda **k: None)
    monkeypatch.setitem(v4.global_server_args_dict, "enable_eplb", eplb)
    monkeypatch.setitem(v4.global_server_args_dict, "ep_dispatch_algorithm", "static")
    monkeypatch.setitem(v4.global_server_args_dict, "moe_mxfp4_fp8_activation", False)
    monkeypatch.setitem(
        v4.global_server_args_dict, "deepseek_v4_mega_moe_max_num_tokens", 16
    )
    config = SimpleNamespace(
        n_shared_experts=None,
        routed_scaling_factor=1.0,
        scoring_func="sqrtsoftplus",
        n_routed_experts=4,
        num_experts_per_tok=2,
        hidden_size=256,
        moe_intermediate_size=128,
        hidden_act="silu",
        norm_topk_prob=True,
    )
    mapping = SimpleNamespace(
        attn=SimpleNamespace(tp_size=1),
        moe=SimpleNamespace(
            ep_size=3, tp_size=1, tp_ep_size=3, tp_rank=0, ep_rank=ep_rank
        ),
    )
    return v4.DeepseekV4MoE(config, mapping, None, 0, "model.layers.0.ffn"), placed


@pytest.mark.parametrize("old_switch", [None, "0", "1"])
def test_v41_petit_eplb_layer_holds_the_route_hash(monkeypatch, old_switch):
    """Under ``--enable-eplb`` every Gluon Petit layer is built with the
    per-route hash (``DeepseekV4MoE.__init__``): views of its
    ``EplbDispatch``'s live tables, its own layer's and rank's salt and its
    placement's counters and row mask. No environment variable chooses it:
    the retired TOKENSPEED_PETIT_EPLB_ROUTE_HASH, set or not, changes
    nothing."""
    if old_switch is None:
        monkeypatch.delenv("TOKENSPEED_PETIT_EPLB_ROUTE_HASH", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_PETIT_EPLB_ROUTE_HASH", old_switch)
    assert v4.DeepseekV4MoE.eplb_route_hash is None
    moe, placed = _built_eplb_layer(monkeypatch)
    dispatch, row_mask = moe.eplb_routing
    replicas, salt, load = moe.eplb_route_hash
    assert replicas.replicas is dispatch.replicas
    assert replicas.num_replicas is dispatch.num_replicas
    assert replicas.replicas.data_ptr() == placed.logical_to_all_physical_map.data_ptr()
    assert salt == replica_hash_salt(0, 1)
    assert load.physical_load is dispatch.physical_load
    assert load.physical_load.data_ptr() == placed.physical_load.data_ptr()
    assert load.rows is row_mask is placed.load_rows


@pytest.mark.parametrize(
    "petit, eplb", [(False, True), (True, False)], ids=["mega_moe", "static"]
)
def test_v41_petit_eplb_route_hash_acts_on_petit_under_online_eplb_only(
    monkeypatch, petit, eplb
):
    """The per-route hash leaves MegaMoE (its own staging launch routes) and
    a static placement (``petit_replica_dispatch`` already hashes per route)
    alone."""
    moe, _ = _built_eplb_layer(monkeypatch, petit=petit, eplb=eplb)
    assert moe.eplb_route_hash is None
    assert (moe.eplb_routing is not None) == eplb


@pytest.mark.parametrize(
    "physical_to_logical", [_REPLICATED, torch.tensor([[2, 3, 0, 1]])]
)
@pytest.mark.parametrize("ep_rank", [0, 1])
def test_v41_petit_eplb_route_hash_routes_per_route_and_counts_once(
    monkeypatch, physical_to_logical, ep_rank
):
    """Verify Petit's routing under online EPLB: each route
    takes the replica of vLLM's per-route hash over the live tables, salted by
    the layer and this source rank, and is counted once at that slot; Petit
    gets the slot ids and no ``routing_prepared``, and the per-row launch
    does not run. Where the per-row hash sends all of a rank's routes of
    logical 0 (even rows only) to one replica, the per-route hash uses both.
    """
    moe, placed = _petit_eplb_route_hash_moe(
        monkeypatch, physical_to_logical, ep_rank, layer_index=5
    )
    rows = 16
    moe.forward_normal(torch.randn(rows, 256, dtype=torch.bfloat16), None, rows, rows)

    ((experts_kwargs),) = moe.experts.calls
    topk = experts_kwargs["topk_output"]
    assert experts_kwargs["routing_prepared"] is None
    logical = torch.arange(rows * 2).view(rows, 2) % 4
    slots = topk.topk_ids.long()
    assert topk.topk_ids.dtype == torch.int32
    assert torch.equal(physical_to_logical[0][slots], logical)
    assert torch.equal(slots, _live_route_hash_slots(placed, logical, 5, ep_rank))
    if physical_to_logical.shape[1] == 6:
        assert set(slots[logical == 0].tolist()) == {0, 2}
        assert set(slots[logical == 1].tolist()) == {1, 4}
        assert not torch.equal(
            slots, _row_hash_slots(physical_to_logical, logical, ep_rank)
        )
    assert torch.equal(topk.topk_weights, torch.full((rows, 2), 0.5))
    assert torch.equal(
        placed.physical_load[0],
        torch.bincount(slots.flatten(), minlength=physical_to_logical.shape[1]),
    )


def test_v41_petit_eplb_route_hash_counts_live_rows_only_and_clamps_filler_ids(
    monkeypatch,
):
    """Verify a padded replay's filler rows reach Petit with a real slot (the
    hash launch clamps their out-of-range ids) but are not counted."""
    moe, placed = _petit_eplb_route_hash_moe(monkeypatch, _REPLICATED)
    rows = 4

    def router(router_logits, top_k, *args, **kwargs):
        ids = torch.arange(rows * top_k).view(rows, top_k) % 4
        ids[1:] = 4  # n_routed_experts: out of range
        return torch.full((rows, top_k), 0.5), ids.to(torch.int32)

    monkeypatch.setattr(v4, "moe_topk", router)
    with placed.load_rows.local_replay(rows, 1):
        moe.forward_normal(
            torch.randn(rows, 256, dtype=torch.bfloat16), None, rows, rows
        )
    ((experts_kwargs),) = moe.experts.calls
    slots = experts_kwargs["topk_output"].topk_ids.long()
    # The filler rows' clamped id 3 has one slot, 5.
    assert slots[1:].tolist() == [[5, 5], [5, 5], [5, 5]]
    expected = torch.bincount(slots[:1].flatten(), minlength=6)
    assert torch.equal(placed.physical_load[0], expected)
    assert int(placed.physical_load.sum()) == 2


def test_v41_petit_eplb_route_hash_counts_only_inside_the_recording_window(
    monkeypatch,
):
    """Verify the device gate of a short window (W < N) gates the counts."""
    moe, placed = _petit_eplb_route_hash_moe(monkeypatch, _REPLICATED, windowed=True)
    gate = placed.load_rows.recording_enabled
    assert gate is not None
    rows = 2
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    gate.fill_(False)
    moe.forward_normal(x, None, rows, rows)
    assert int(placed.physical_load.sum()) == 0
    gate.fill_(True)
    moe.forward_normal(x, None, rows, rows)
    assert int(placed.physical_load[0].sum()) == rows * 2


def test_v41_petit_eplb_route_hash_follows_an_in_place_placement_switch(
    monkeypatch,
):
    """Verify the per-route hash reads the live tables: a rebalance's
    in-place rewrite (``switch_layer``) reaches the next call of the layer
    built at the first placement, as a captured graph replays it."""
    moe, placed = _petit_eplb_route_hash_moe(monkeypatch, _REPLICATED)
    rows = 8
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    logical = torch.arange(rows * 2).view(rows, 2) % 4
    moe.forward_normal(x, None, rows, rows)
    before = moe.experts.calls[-1]["topk_output"].topk_ids.long()
    assert torch.equal(_REPLICATED[0][before], logical)
    new_map = torch.tensor([[3, 0, 1, 0, 2, 1]])
    prepared = placed.prepare_layers((0,), new_map)
    placed.switch_layer(prepared, 0)
    placed.physical_load.zero_()
    moe.forward_normal(x, None, rows, rows)
    slots = moe.experts.calls[-1]["topk_output"].topk_ids.long()
    assert torch.equal(new_map[0][slots], logical)
    assert torch.equal(slots, _live_route_hash_slots(placed, logical, 0, 0))
    assert set(slots[logical == 0].tolist()) == {1, 3}
    assert torch.equal(
        placed.physical_load[0], torch.bincount(slots.flatten(), minlength=6)
    )


def test_v41_petit_eplb_route_hash_counts_a_dspark_draft_apart(monkeypatch):
    """Verify a DSpark draft layer (its own trivial placement under
    ``--eplb-balance-draft``) counts its routes into its own placement's
    counters and the target layer into the target's."""
    target, target_placed = _petit_eplb_route_hash_moe(
        monkeypatch, _REPLICATED, layer_index=5
    )
    draft, draft_placed = _petit_eplb_route_hash_moe(
        monkeypatch, torch.tensor([[0, 1, 2, 3]]), layer_index=0
    )
    assert target.eplb_route_hash[2].physical_load is not (
        draft.eplb_route_hash[2].physical_load
    )
    rows = 4
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    draft.forward_normal(x, None, rows, rows)
    assert int(target_placed.physical_load.sum()) == 0
    assert draft_placed.physical_load[0].tolist() == [2, 2, 2, 2]
    target.forward_normal(x, None, rows, rows)
    assert draft_placed.physical_load[0].tolist() == [2, 2, 2, 2]
    slots = target.experts.calls[-1]["topk_output"].topk_ids.long()
    assert torch.equal(
        target_placed.physical_load[0], torch.bincount(slots.flatten(), minlength=6)
    )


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


def _bare_decoder_layer():
    layer = v41.DeepseekV41DecoderLayer.__new__(v41.DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    return layer


def test_reference_decode_region(monkeypatch):
    ref = v41.reference_decode
    monkeypatch.delenv(ref.REGIONS.switch, raising=False)
    assert ref.REGIONS.forced() is None
    monkeypatch.setenv(ref.REGIONS.switch, "0")
    assert ref.REGIONS.forced() is False
    monkeypatch.setenv(ref.REGIONS.switch, "1")
    assert ref.REGIONS.forced() is True
    assert ref.supported("gfx950", 5120, 2304, 384, 6, 8)
    assert ref.supported("gfx950", 5120, 2304, 128, 3, 8)
    assert not ref.supported("gfx942", 5120, 2304, 384, 6, 8)
    assert not ref.supported("gfx950", 5120, 2560, 384, 6, 8)
    assert not ref.supported("gfx950", 5120, 2304, 416, 6, 8)
    assert not ref.supported("gfx950", 5120, 2304, 128, 6, 8)
    assert not ref.supported("gfx950", 5120, 2304, 384, 6, 4)
    monkeypatch.setenv(ref.REGIONS.switch, "yes")
    with pytest.raises(ValueError, match=ref.REGIONS.switch):
        ref.REGIONS.forced()
    key = ref.RegionKey("gfx950", "v41", "ep8", heads=64)
    ladder = ref.Span(1, ref.CAPACITY)
    assert ref.RECTANGULAR.outside_spans(key, within=ladder) == [ladder]
    monkeypatch.setenv(ref.RECTANGULAR.switch, "yes")
    with pytest.raises(ValueError, match=ref.RECTANGULAR.switch):
        ref.RECTANGULAR.forced()


@pytest.mark.parametrize(
    "counts,expected",
    [
        (None, None),
        ([0] * 8, None),
        ([1] * 7, None),
        ([1] * 7 + [-1], None),
        ([0] * 7 + [1], 1),
        ([0, 60, 120, 420, 480, 498, 432, 960], 960),
        ([800] * 8, 800),
        ([1] * 7 + [1024], 1024),
        ([1] * 7 + [1025], None),
    ],
)
def test_reference_decode_collective_choice(counts, expected):
    layer = _bare_decoder_layer()
    ctx = SimpleNamespace(
        forward_mode=v41.ForwardMode.DECODE,
        all_decode_or_idle=True,
        global_num_tokens=counts,
        query_shard=None,
    )
    assert layer._reference_maximum(ctx) is None
    layer.decode_layer = object()
    for mode in (v41.ForwardMode.DECODE, v41.ForwardMode.IDLE):
        ctx.forward_mode = mode
        assert layer._reference_maximum(ctx) == expected
        # A draft call is locally DECODE even beside a prompt on another rank.
        ctx.all_decode_or_idle = False
        assert layer._reference_maximum(ctx) is None
        ctx.all_decode_or_idle = True
    for mode in (v41.ForwardMode.MIXED, v41.ForwardMode.EXTEND):
        ctx.forward_mode = mode
        assert layer._reference_maximum(ctx) is None


@pytest.fixture
def reference_replay(monkeypatch):
    moe, placed = _petit_eplb_route_hash_moe(monkeypatch, _REPLICATED, windowed=True)
    moe.experts.top_k = 2
    moe.routed_scaling_factor = 1.5
    logical = torch.arange(8, dtype=torch.int32).view(4, 2) % 4
    x = torch.ones(4, 256, dtype=torch.bfloat16)
    return moe, placed, logical, x


@pytest.mark.parametrize("serial", [False, True])
def test_reference_decode_live_replay_and_idle(monkeypatch, reference_replay, serial):
    moe, placed, logical, x = reference_replay
    events = []
    inputs = (x, x[:, :8])
    weights = object()

    def router(rows, factor, *, is_padding):
        assert rows is x and factor == 1.5
        events.append("router")
        return torch.full((4, 2), 0.75), logical.masked_fill(is_padding[:, None], -1)

    def ep(codes, scales, packed, scores, slots, *, rows_hint):
        assert packed is weights and rows_hint == 498
        events.append("routed")
        if not len(codes):
            assert scales is None and slots.shape == scores.shape == (0, 2)
            return codes
        assert codes is x and scales is inputs[1]
        assert slots[2:].eq(-1).all() and scores[2:].eq(0).all()
        assert scores[:2].eq(0.75).all()
        assert torch.equal(current[0, slots[:2].long()], logical[:2])
        return x * 2

    def shared(rows, *, x_quantized):
        assert rows is x and x_quantized is inputs
        events.append("shared")
        return x * 3

    monkeypatch.setattr(moe, "_forward_shared_experts", shared)

    def serial_shared(codes, scales):
        assert codes is x and scales is inputs[1]
        events.append("serial")
        return x * 4

    decode = SimpleNamespace(
        ep=ep,
        router=router,
        weights=weights,
        serial_shared=serial_shared if serial else None,
    )
    for current in (_REPLICATED, torch.tensor([[3, 0, 1, 0, 2, 1]])):
        placed.switch_layer(placed.prepare_layers((0,), current), 0)
        placed.physical_load.zero_()
        for recording in (False, True):
            placed.load_rows.recording_enabled.fill_(recording)
            events.clear()
            with placed.load_rows.local_replay(4, 2):
                y = moe.forward_reference_decode(
                    decode, x, None, 498, inputs, allow_local_post=False
                )
            assert events == ["router", "routed", "serial" if serial else "shared"]
            assert torch.equal(y, x * (6 if serial else 5))
            assert int(placed.physical_load.sum()) == (4 if recording else 0)
    # A supported local post still owns both the down projection and the add.
    events.clear()
    moe.shared_experts = SimpleNamespace(gate_up_proj=object())
    decode.shared_activation = lambda pair, proj: pair
    decode.down = object()
    with placed.load_rows.local_replay(4, 2):
        post = moe.forward_reference_decode(
            decode, x, None, 498, inputs, allow_local_post=True
        )
    assert isinstance(post, v41.reference_decode.DecodePost)
    assert post.activation is inputs and post.down is decode.down
    assert torch.equal(post.routed, x * 2) and events == ["router", "routed"]
    events.clear()
    y = moe.forward_reference_decode(
        decode, x[:0], None, 498, None, allow_local_post=True
    )
    assert y.shape == (0, 256) and events == ["routed"]


@pytest.mark.parametrize("single", [False, True])
def test_reference_decode_slots_move_with_petit(single):
    from tokenspeed_kernel.ops.moe.gluon import _GluonPetitState

    def zeros(n, k):
        return torch.zeros(2, n, k, dtype=torch.uint8)

    layer = SimpleNamespace(
        num_local_experts=2,
        w13_weight=zeros(4608, 2560),
        w13_weight_scale=zeros(4608, 160),
        w2_weight=zeros(5120, 1152),
        w2_weight_scale=zeros(5120, 72),
    )
    # In the first 32 rows: 16 gate rows then 16 up rows, with
    # scale bytes for the same gate and up lane adjacent in a word.
    layer.w13_weight[1, 2304, 0] = 17
    layer.w13_weight_scale[1, 2304, 0] = 23
    layer.w2_weight[1, 1, 0] = 31
    layer.w2_weight_scale[1, 16, 0] = 47
    slots = v41.reference_decode.pack_slots(layer)
    petit = [zeros(1, 1) for _ in range(4)]
    if single:
        state = _GluonPetitState(
            None, slots[0], slots[2], slots[1], slots[3], None, None
        )
        assert len(state.slot_tensors()) == 4
        assert sum(t[0].nbytes for t in state.slot_tensors()) == 18800640
        assert all(a is b for a, b in zip(state.decode_slots, slots, strict=True))
    else:
        state = _GluonPetitState(None, *petit, None, None, extra_slots=slots)
        assert len(state.slot_tensors()) == 8
    views = v41.reference_mixed.expert_views(slots)
    for bank in state.slot_tensors():
        bank[0].copy_(bank[1])
    for view, bank in zip(views, slots, strict=True):
        assert view.data_ptr() == bank.data_ptr()
        assert torch.equal(view.view_as(bank)[0], bank[1])
    for bank, offset, value in zip(slots, (40960, 1, 16, 1), (17, 23, 31, 47)):
        assert bank[0].flatten()[offset].item() == value


def test_reference_decode_packed_slots_keep_row_order():
    slots = torch.tensor([[2, -1, 9, 99], [0, 3, 4, 5], [-1, 7, 7, 8]])
    lengths = torch.tensor([3, 0, 4])
    indptr, packed = v41.reference_decode.ragged_slots(slots, lengths)
    assert indptr.tolist() == [0, 2, 2, 5]
    assert packed[:5].tolist() == [2, 9, 7, 7, 8]
    assert packed.numel() == slots.numel()
    assert packed.dtype == indptr.dtype == torch.int32


@pytest.mark.parametrize("experts,k", [(384, 6), (128, 3)])
@pytest.mark.parametrize(
    "switch,local", [(None, False), ("0", False), ("1", False), ("1", True)]
)
@pytest.mark.parametrize("mixed", [None, "0", "1"])
def test_reference_decode_model_plan(monkeypatch, experts, k, switch, local, mixed):
    layer = _decode_model_layer(monkeypatch, experts, k, switch, local, mixed)
    _check_reference_plan(monkeypatch, layer, experts, k, switch, local, mixed)


def _decode_model_layer(monkeypatch, experts, k, switch, local, mixed):
    from test.runtime import test_deepseek_v41_model as model

    mapping = v41.Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=1,
        attn_dp_size=8,
        dense_tp_size=1,
        moe_ep_size=8,
    )
    cfg = model._config()
    cfg.hidden_size, cfg.moe_intermediate_size = 5120, 2304
    cfg.num_attention_heads, cfg.head_dim, cfg.qk_rope_head_dim = 64, 512, 64
    cfg.q_lora_rank, cfg.o_groups, cfg.o_lora_rank = 1280, 8, 1024
    cfg.n_routed_experts, cfg.num_experts_per_tok = experts, k
    placement = _placement(torch.arange(experts)[None], 0, (0,) * 8, local_rows=True)
    model._mock_loader_hardware(monkeypatch, mapping)
    for module in (v4, v41, model.expert_module):
        monkeypatch.setattr(
            module, "get_moe_backend", lambda: model.MoeBackend.GLUON_PETIT
        )
    monkeypatch.setattr(v4, "get_global_expert_location_metadata", lambda: placement)
    monkeypatch.setattr(
        "tokenspeed.runtime.moe.expert_location._global_expert_location_metadata",
        placement,
    )
    monkeypatch.setattr(
        model.expert_module,
        "kernel_moe_plan",
        lambda *a, **kw: dict(
            solution="gluon",
            support_routing=False,
            supports_precomputed_topk=True,
            supports_deferred_finalize=False,
            topk_weights_dtype=torch.float32,
            apply_kernel_name="gluon_petit_mxfp4_megamoe_apply",
            weight_preprocessor=None,
            warmup=None,
        ),
    )
    for key, value in dict(
        enable_eplb=True,
        ep_dispatch_algorithm="static",
        numerics="auto",
        enable_memory_saver=False,
        enable_dp_local_cuda_graph=local,
        moe_mxfp4_fp8_activation=False,
    ).items():
        monkeypatch.setitem(v4.global_server_args_dict, key, value)
    name = v41.reference_mixed.REGIONS.switch
    if mixed is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, mixed)
    name = v41.reference_decode.REGIONS.switch
    if switch is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, switch)
    with model.set_default_torch_dtype(torch.bfloat16), torch.device("meta"):
        layer = v41.DeepseekV41DecoderLayer(
            cfg, mapping, 0, 20, model._quant(), "model.layers.0", None, None, None
        )
    return layer


def _check_reference_plan(monkeypatch, layer, experts, k, switch, local, mixed):
    assert bool(layer.ffn.experts.plan.get("reference_decode")) == (
        switch == "1" and not local
    )
    assert bool(layer.ffn.experts.plan.get("reference_mixed")) == (
        mixed == "1" and experts == 384 and not local
    )
    assert layer.mixed_layer is None
    assert layer.decode_layer is None
    if switch == "1" and local:
        wrapper = SimpleNamespace(
            post_load_weights=lambda: None, model=SimpleNamespace(layers=[layer])
        )
        with pytest.raises(RuntimeError, match="eligible EP8 plan on every layer"):
            v41.DeepseekV41ForCausalLM.post_quant_warmup(wrapper)
    if switch != "1" or local:
        return
    pytest.importorskip("amd_kernels", minversion="20261215.1+4e5d7fd")
    from amd_kernels import moe

    ref = v41.reference_decode
    assert (
        moe.expert_parallel_blocker(
            0,
            8,
            None,
            torch.device("meta"),
            hidden=5120,
            inter=2304,
            top_k=k,
            experts_per_rank=experts // 8,
            max_tokens=ref.CAPACITY,
        )
        is None
    )
    monkeypatch.setattr(
        moe, "prepare_router_topk", lambda w, b, top_k: (w.shape, b.shape, top_k)
    )
    ep = object()
    with torch.device("meta"):
        layer.ffn.experts._moe_backend_state = SimpleNamespace(
            decode_slots=ref.pack_slots(layer.ffn.experts)
        )
        bound = _check_reference_output_first_use(monkeypatch, layer, ep)
    assert bound.ep is ep and bound.router == ((experts, 5120), (experts,), k)
    assert bound.down[0].shape == (5120, 2304)
    assert bound.gate_up[0].shape == (4608, 5120)
    assert layer.attn.decode_q[0].shape == (32768, 1280)
    assert layer.attn.decode_qkv[0].shape == (1792, 5120)
    assert layer.attn.decode_wo_b[0].shape == (5120, 8192)
    assert layer.attn.decode_output is None  # meta weights
    # A loaded plan retains the projection shuffles and scales for graph replay.
    layer.decode_layer = bound
    wrapper = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    for distributed in (False, True):
        reason = v41.DeepseekV41ForCausalLM.weight_update_rejection(
            wrapper, distributed=distributed
        )
        assert "Restart the reference decode experiment" in reason


@pytest.mark.parametrize("experts,k", [(384, 6), (128, 3)])
@pytest.mark.parametrize(
    "switch,available,local",
    [
        (None, True, False),
        ("0", True, False),
        ("1", False, False),
        ("1", True, True),
        ("1", True, False),
    ],
)
def test_ep8_decode_plan(monkeypatch, experts, k, switch, available, local):
    from dataclasses import replace

    ref = v41.reference_decode
    if switch is None:
        monkeypatch.delenv(ref.EP8_DECODE.switch, raising=False)
    else:
        monkeypatch.setenv(ref.EP8_DECODE.switch, switch)
    hardware = replace(
        v41.current_platform(), device_name="AMD Instinct MI355X", sm_count=256
    )
    monkeypatch.setattr(v41, "current_platform", lambda: hardware)
    calls = []
    monkeypatch.setattr(
        ref, "ep8_dependencies", lambda: calls.append(True) or available
    )
    layer = _decode_model_layer(monkeypatch, experts, k, None, local, None)
    enabled = switch == "1" and not local
    assert bool(calls) == enabled
    assert bool(layer.ffn.experts.plan.get("ep8_decode")) == (enabled and available)
    assert not layer.ffn.experts.plan.get("reference_decode")
    assert not layer.attn.prepare_reference_output
    if not enabled or not available:
        return
    pytest.importorskip("amd_kernels")
    from amd_kernels import moe, norm

    monkeypatch.setattr(moe, "warmup_router_topk", lambda *args: None)
    monkeypatch.setattr(norm, "warmup_mhc_post_collapse_rmsnorm", lambda *args: None)
    monkeypatch.setattr(ref, "prepare_ep", lambda *args: ("ep", "views"))
    monkeypatch.setattr(ref.SerialShared, "prepare", lambda *args, ep8: ep8)
    layer.ffn.experts._moe_backend_state = SimpleNamespace(decode_slots=())
    with torch.device("meta"):
        bound = ref.DecodeLayer.prepare(layer, None, None)
    assert bound.ep == "ep" and bound.serial_shared
    assert layer.attn.ep8_decode
    assert layer.attn.decode_output is layer.attn.decode_query is None
    assert bound.attn_pack is bound.ffn_pack is None
    shared = layer.ffn.shared_experts
    for linear in (shared.gate_up_proj, shared.down_proj):
        assert linear.weight is linear.quant_method.decode_weight


def _check_reference_output_first_use(monkeypatch, layer, ep):
    """Run the real first-call input builders and dispatch without launching kernels."""
    from amd_kernels import warm_up
    from amd_kernels.gemm.mxfp8_common import gemm
    from amd_kernels.gemm.mxfp8_grouped_g8_n1024_k4096 import host as grouped
    from amd_kernels.gemm.mxfp8_n5120_k8192 import host as down

    # A fresh worker, compiling in process. Only device work is unavailable.
    monkeypatch.setattr(warm_up, "_warmed", set())
    monkeypatch.setattr(warm_up, "_workers", 1)
    monkeypatch.setattr(warm_up, "_hook_compiler", lambda: None)
    monkeypatch.setattr(grouped, "_WORKSPACES", {})
    monkeypatch.setattr(grouped, "_launch", lambda *args: None)
    monkeypatch.setattr(gemm, "_warmed_weights", {})
    monkeypatch.setattr(gemm, "_warmup_weight", lambda *args: None)
    monkeypatch.setattr(
        down, "_run_rows", lambda table, x, w, s: x.new_empty((len(x), len(w)))
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    ref = v41.reference_decode
    attn = layer.attn
    # The grouped host checks that input and output have distinct addresses.
    attn.decode_wo_a = ref.grouped_weight(
        torch.empty(8192, 4096, dtype=torch.float8_e4m3fn, device="cpu"),
        torch.empty(256, 128, dtype=torch.uint8, device="cpu"),
    )
    bound = ref.DecodeLayer.prepare(layer, None, ep)
    ready = warm_up.warmed()
    for rows in (960, 769, 1024, 768, 6):
        x = torch.empty(rows, 8, 4096, dtype=torch.float8_e4m3fn, device="cpu")
        scales = torch.empty(rows, 1024, dtype=torch.uint8, device="cpu")
        result = ref.project_output(x, scales, attn.decode_wo_a, attn.decode_wo_b)
        if rows >= 769:
            assert result.shape == (rows, 5120) and result.dtype == torch.bfloat16
        else:
            codes, exponents = result
            assert codes.shape == (rows, 8192) and codes.dtype == torch.float8_e4m3fn
            assert exponents.shape == (rows, 256) and exponents.dtype == torch.uint8
        assert warm_up.warmed() == ready
    for entry in (grouped.grouped_gemm, grouped.grouped_gemm_mxfp8, down.mxfp8_linear):
        assert (entry.entry.name, ()) in ready
    return bound


def test_reference_output_handoff(monkeypatch):
    """Only the reference grouped codes can reach the prepared wo_b runner."""
    pytest.importorskip("amd_kernels", minversion="20261215.1+4e5d7fd")
    from amd_kernels import gemm

    ref = v41.reference_decode
    monkeypatch.setenv(ref.REGIONS.switch, "1")
    layer = v41.DeepseekV41Attention.__new__(v41.DeepseekV41Attention)
    torch.nn.Module.__init__(layer)
    layer.mapping = v41.Mapping(rank=0, world_size=8, attn_dp_size=8, moe_ep_size=8)
    layer.n_local_heads, layer.n_local_groups, layer.head_dim = 64, 8, 512
    layer.wo_a = torch.nn.Linear(1, 1)
    layer.wo_a_decode_weight = layer.wo_a_decode_scales = None
    layer.decode_wo_a = (
        torch.empty(8192, 4096, device="meta"),
        torch.empty(8, 32, 128, device="meta"),
    )
    layer.decode_wo_b = (torch.empty(5120, 8192, device="meta"), None)
    layer.wo_b = lambda x, scale, out: ("original", None)
    codes = torch.empty(769, 8192, dtype=torch.float8_e4m3fn)
    scales = torch.empty(769, 256, dtype=torch.uint8)
    x = torch.empty(769, 64, 512, dtype=torch.float8_e4m3fn)
    xs = torch.empty(769, 1024, dtype=torch.uint8)
    large = torch.empty(769, 5120, dtype=torch.bfloat16)
    monkeypatch.setattr(
        gemm,
        "mxfp8_grouped_gemm_mxfp8",
        lambda x, *args: (codes[: len(x)], scales[: len(x)]),
    )
    monkeypatch.setattr(gemm, "mxfp8_grouped_gemm", lambda x, *args: large)
    monkeypatch.setattr(gemm, "mxfp8_linear", lambda z, *args: z)
    monkeypatch.setattr(
        v41,
        "grouped_mxfp8_projection_quantize_fp8",
        lambda x, *args, **kw: (codes[: len(x)], scales[: len(x)]),
    )

    def run(
        m, *, mode=v41.ForwardMode.DECODE, all_decode=True, shard=None, maximum=None
    ):
        ctx = v41.ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=94,
            num_extends=0,
            input_num_tokens=m,
            forward_mode=mode,
            output_layout=None,
            all_decode_or_idle=all_decode,
            query_shard=shard,
            global_num_tokens=[0] * 7 + [maximum or m],
        )
        return layer._project_output_mxfp8(x[:m], xs[:m], True, decode_ctx=ctx)

    def project(z, s):
        assert z.data_ptr() == codes.data_ptr() and s.data_ptr() == scales.data_ptr()
        return ("prepared", len(z))

    layer.decode_output = None
    assert run(564) == "original"
    layer.decode_output = project
    assert isinstance(run(64), ref.DecodePost)
    for rows in (65, 564, 768):
        assert run(rows) == ("prepared", rows)
    assert run(769) is large
    assert run(564, all_decode=False) == "original"
    assert run(564, mode=v41.ForwardMode.MIXED) == "original"
    assert run(564, mode=v41.ForwardMode.EXTEND) == "original"
    assert run(564, shard=object()) == "original"
    assert run(564, maximum=1025) == "original"
    layer.decode_output = lambda z, s: None
    assert run(564) == "original"
    layer.decode_output = project
    layer.decode_wo_a = None
    assert run(564) == "original"


@pytest.mark.parametrize(
    "force,all_decode,maximum,selected",
    [
        (False, True, 960, False),
        (True, False, 960, False),
        (True, True, 1025, False),
        (True, True, 960, True),
    ],
)
def test_reference_decode_ffn_dispatch(force, all_decode, maximum, selected):
    layer = _bare_decoder_layer()
    layer.decode_layer = object() if force else None
    counts = [6] * 7 + [maximum]
    ctx = SimpleNamespace(
        query_shard=None,
        all_decode_or_idle=all_decode,
        global_num_tokens=counts,
        collective_num_tokens=None,
        collective_global_num_tokens=None,
        forward_mode=v41.ForwardMode.DECODE,
    )
    layer.comm_manager = SimpleNamespace(
        mapping=SimpleNamespace(
            attn=SimpleNamespace(has_dp=True), moe=SimpleNamespace(tp_ep_rank=0)
        ),
        moe_tp_ep_group_scattered_num_tokens=lambda ctx: counts,
    )
    x = torch.empty(6, 5120, device="meta", dtype=torch.bfloat16)

    class FFN:
        owns_ep_communication = use_gluon_petit = True
        use_mega_moe = False

        def forward_reference_decode(
            self, decode, rows, mask, hint, inputs, *, allow_local_post
        ):
            assert decode is layer.decode_layer and rows is x and hint == maximum
            return "reference"

        def __call__(self, rows, mask, total, limit, **kwargs):
            assert rows is x and total == sum(counts) and limit == maximum
            assert kwargs["min_num_tokens_per_gpu"] == 6
            return "petit"

    layer.ffn = FFN()
    result = layer._forward_ffn(x, None, ctx, defer_reduce=False, staging=None)
    assert result == ("reference" if selected else "petit")


def _reference_checkpoint():
    generator = torch.Generator().manual_seed(121)

    def bank(n, k):
        return torch.randint(256, (1, n, k), dtype=torch.uint8, generator=generator)

    layer = SimpleNamespace(
        num_local_experts=1,
        w13_weight=bank(4608, 2560),
        w13_weight_scale=bank(4608, 160),
        w2_weight=bank(5120, 1152),
        w2_weight_scale=bank(5120, 72),
    )
    return layer, bank


@pytest.mark.parametrize("wheel", [None, "cp314-cp314-linux_x86_64"])
def test_reference_mixed_rejects_missing_or_foreign_runtime(monkeypatch, wheel):
    from importlib import metadata

    from packaging import tags

    def distribution(name):
        assert name == "amd-mori"
        if wheel is None:
            raise metadata.PackageNotFoundError(name)
        return SimpleNamespace(version="1.2.4", read_text=lambda path: f"Tag: {wheel}")

    monkeypatch.setattr(metadata, "distribution", distribution)
    monkeypatch.setattr(tags, "sys_tags", lambda: ["cp312-cp312-linux_x86_64"])
    with pytest.raises(RuntimeError, match="amd-mori==1.2.4"):
        v41.reference_mixed.prepare_runtime(None, (), 40)


def test_reference_mixed_rejects_unverified_source(tmp_path, monkeypatch):
    monkeypatch.setenv("AITER_AOT_IMPORT", "1")
    monkeypatch.delenv("AITER_TRITON_ONLY", raising=False)
    (tmp_path / "experiment.sha256").write_text("# Unverified package\n")
    with pytest.raises(RuntimeError, match="verified AITER source manifest"):
        v41.reference_mixed._verify_source(tmp_path)


@pytest.fixture
def mixed_source():
    import os
    from importlib.metadata import distribution

    if os.environ.get("AITER_AOT_REPLAY") != "1":
        pytest.skip("requires the mixed EXPERIMENT host replay environment")
    return distribution("amd-mori").locate_file("")


@pytest.fixture
def mixed_heap_key(mixed_source, heap):
    import os
    from unittest.mock import patch

    name = "MORI_SHMEM_HEAP_SIZE"
    # Restore even a previously absent key that prepare_runtime's setdefault adds.
    with patch.dict(os.environ):
        if heap is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = heap
        yield name


@pytest.mark.parametrize("heap", [None, "64G", "8G"])
def test_reference_mixed_source_runtime(mixed_heap_key, monkeypatch, heap):
    import os

    # Exercise the actual imports, stopping at rank validation before MoRI
    # registration, device discovery or symmetric allocation.
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    with pytest.raises(ValueError, match="eight local devices"):
        v41.reference_mixed.prepare_runtime(None, (), 40)
    assert os.environ[mixed_heap_key] == ("64G" if heap is None else heap)


@pytest.mark.parametrize("heap", ["", "8g", "9G"])
def test_reference_mixed_rejects_unsupported_heap(mixed_heap_key):
    with pytest.raises(ValueError, match=mixed_heap_key):
        v41.reference_mixed.prepare_runtime(None, (), 40)


@pytest.mark.parametrize(
    "path, reason",
    [
        (None, "Missing"),
        ("aiter/_version.py", "Changed"),
        ("aiter/ops/flydsl/kernels/mega_moe/mega_moe_v2.py", "Changed"),
        ("aiter/_version.so", "Unexpected"),
    ],
)
def test_reference_mixed_rejects_altered_source(mixed_source, tmp_path, path, reason):
    manifest = "experiment.sha256"
    (tmp_path / manifest).write_bytes((mixed_source / manifest).read_bytes())
    if path:
        (tmp_path / path).parent.mkdir(parents=True)
        (tmp_path / path).write_bytes(b"")
    with pytest.raises(RuntimeError, match=f"{reason} mixed EXPERIMENT file"):
        v41.reference_mixed._verify_source(tmp_path)


@pytest.mark.parametrize(
    "name", ["aiter._version", "chip_info", "hipify.hipify_python", "libmori_pybinds"]
)
def test_reference_mixed_rejects_cached_shadow(mixed_source, monkeypatch, name):
    import sys

    monkeypatch.setitem(sys.modules, name, torch)
    with pytest.raises(RuntimeError, match=f"shadowed {name}"):
        v41.reference_mixed.check_packages()


def test_reference_mixed_rejects_source_shadow(mixed_source, tmp_path, monkeypatch):
    (tmp_path / "aiter.py").write_text("raise AssertionError('shadow imported')")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(RuntimeError, match="shadowed aiter"):
        v41.reference_mixed.check_packages()


@pytest.mark.parametrize("name", ["aiter", "mori"])
def test_reference_mixed_rejects_redirected_package(
    mixed_source, monkeypatch, tmp_path, name
):
    import importlib

    monkeypatch.setattr(importlib.import_module(name), "__path__", [str(tmp_path)])
    with pytest.raises(RuntimeError, match=f"shadowed {name}"):
        v41.reference_mixed.check_packages()


def test_reference_mixed_rejects_cached_version(mixed_source, monkeypatch):
    from aiter import _version

    monkeypatch.setattr(_version, "__version__", "0.1.31")
    with pytest.raises(RuntimeError, match="requires AITER 0.1.31.post1"):
        v41.reference_mixed.check_packages()


def test_reference_mixed_requires_source_mode(mixed_source, monkeypatch):
    monkeypatch.delenv("AITER_AOT_IMPORT")
    with pytest.raises(RuntimeError, match="AITER_AOT_IMPORT=1"):
        v41.reference_mixed.check_packages()


def test_reference_mixed_aiter_views():
    pytest.importorskip("aiter.ops.shuffle")
    layer, _ = _reference_checkpoint()
    slots = v41.reference_decode.pack_slots(layer)
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    expected = (
        shuffle_weight_a16w4(layer.w13_weight, 16, True),
        shuffle_scale_a16w4(layer.w13_weight_scale.flatten(0, 1), 1, True),
        shuffle_weight_a16w4(layer.w2_weight, 16, False),
        shuffle_scale_a16w4(layer.w2_weight_scale.flatten(0, 1), 1, False),
    )
    for view, oracle in zip(
        v41.reference_mixed.expert_views(slots), expected, strict=True
    ):
        assert torch.equal(view, oracle)


def test_reference_decode_checkpoint_layout():
    """Compare both models' bytes with the pinned library's checkpoint loader."""
    pytest.importorskip("amd_kernels", minversion="20261215.1+4e5d7fd")
    from amd_kernels import gemm, moe

    ref = v41.reference_decode
    layer, bank = _reference_checkpoint()
    slots = ref.pack_slots(layer)
    for k in (3, 6):
        opts = dict(world=8, top_k=k, hidden=5120, inter=2304)
        source = moe.fused_ep_expert_weights(
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            **opts,
        )
        bound = moe.fused_ep_expert_weights(*slots, shuffled=True, **opts)
        for slot, name in zip(
            slots, ("w13", "w13_scale", "w2", "w2_scale"), strict=True
        ):
            assert slot.data_ptr() == getattr(bound, name).data_ptr()
            assert torch.equal(slot.flatten(), getattr(source, name).flatten())
    linear = SimpleNamespace(
        weight=bank(5120, 2304)[0].view(torch.float8_e4m3fn),
        weight_scale_inv=bank(5120, 72)[0],
        quant_method=SimpleNamespace(decode_weight=None),
    )
    expected = gemm.preshuffle_mxfp8_weight(linear.weight, linear.weight_scale_inv)
    for actual, wanted in zip(ref.dense_weight(linear), expected, strict=True):
        assert torch.equal(actual.view(torch.uint8), wanted.view(torch.uint8))
    for routed in (True, False):
        pack = ref.MixWeights.prepare(torch.zeros(24, 20480), routed=routed)
        assert pack.gates.numel() and pack.seam.numel()
    grouped = ref.grouped_weight(
        bank(8192, 4096)[0].view(torch.float8_e4m3fn), bank(256, 128)
    )
    assert (
        gemm.mxfp8_grouped_gemm_mxfp8_blocker(
            torch.empty(6, device="meta"), None, *grouped
        )
        is None
    )


def test_reference_decode_delayed_join(monkeypatch):
    import sys

    ref = v41.reference_decode
    residual = torch.zeros(6, 4, 5120, dtype=torch.bfloat16)
    x = residual[:, 0].contiguous()
    pre, post, comb = torch.zeros(6, 4), torch.ones(6, 4), torch.ones(6, 4, 4)
    codes = x.to(torch.float8_e4m3fn)
    scales = torch.zeros(6, 160, dtype=torch.uint8)
    norm = SimpleNamespace(weight=x[0], variance_epsilon=1e-6)
    pack = ref.MixWeights(object(), object())
    routed = torch.ones_like(x)
    pending = v41.V41HCPost(
        ref.DecodePost((x, scales), (codes, scales), routed), post, comb, None
    )
    updated = torch.ones_like(residual)
    gates = object()

    def gemm(a, b, w, s, r, p, c, q, fn, *, routed):
        assert a is codes and b is scales and w is x and s is scales
        assert r is residual and p is post and c is comb and q is pre
        assert routed is pending.x.routed and fn is pack.gates
        return updated, x, gates, None

    def finish(partial, rows, scale, base, weight, **kw):
        assert partial is gates and rows is x and weight is norm.weight
        assert kw["quant"] and kw["sinkhorn_repeat"] == 20
        return post.unsqueeze(-1), comb, x, pre, codes, scales

    def unexpected(*args, **kw):
        pytest.fail("unexpected unfused join")

    monkeypatch.setitem(
        sys.modules, "amd_kernels.gemm", SimpleNamespace(mxfp8_postmix_gates_gemm=gemm)
    )
    monkeypatch.setitem(
        sys.modules,
        "amd_kernels.norm",
        SimpleNamespace(
            mhc_post_pre_rmsnorm_blocker=lambda rows: None,
            mhc_post_pre_rmsnorm=unexpected,
            mhc_gate_finish=finish,
        ),
    )
    r, y, mixes, quant = v41._v41_hc_post_pre(
        residual,
        pre,
        pending,
        hc_weights=(None, None, None),
        packed_weight=None,
        norm=norm,
        hc_norm_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        prefer_overlap=False,
        quantize_fp8=True,
        fp8_staging=None,
        decode_pack=pack,
    )
    assert r is updated and y is x
    assert mixes[0] is pre and torch.equal(mixes[1], post) and mixes[2] is comb
    assert quant.codes is codes and quant.scales is scales


def test_reference_decode_logits_still_masked(monkeypatch):
    from test.runtime import test_deepseek_v41_model as model

    monkeypatch.setitem(
        v41.global_server_args_dict, "disable_deepseek_v41_token_blacklist", False
    )
    proc = v41._DeepseekV41LogitsProcessor(
        model._config(), dp_lm_head_tp=False, attn_tp_size=1
    )
    x = torch.ones(2, 4)
    head = torch.nn.Linear(4, 8, bias=False)

    class Head:
        def blocker(self, rows):
            return None

        def __call__(self, rows):
            return rows.new_ones(2, 8)

    proc.decode_head = Head()
    metadata = SimpleNamespace(
        forward_mode=v41.ForwardMode.DECODE,
        all_decode_or_idle=True,
        global_num_tokens=[120] * 8,
    )
    logits, counts, local = proc._compute_logits(
        x, head, metadata, embedding_bias=None, plan=None
    )
    assert counts is local is None
    assert logits[:, [0, 2]].isneginf().all() and logits[:, [1, 3]].eq(1).all()
    metadata.all_decode_or_idle = False
    monkeypatch.setattr(proc, "_project_logits", lambda *args: x)
    assert (
        proc._compute_logits(x, head, metadata, embedding_bias=None, plan=None)[0] is x
    )


@pytest.mark.parametrize("rows", [6, 128, 129, 528, 768, 769, 786, 1024])
@pytest.mark.parametrize("early", [False, True])
def test_reference_decode_rectangular(monkeypatch, rows, early):
    """EXPERIMENT: check attention dispatch with pending and completed SWA writes.

    The cache marker distinguishes a single write before attention from
    a missing or repeated write. Device operations return route markers.
    """
    from dataclasses import replace
    from test.runtime import test_deepseek_v41_cache as cache

    from tokenspeed_kernel.ops import quantization
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected

    pytest.importorskip("amd_kernels", minversion="20261215.1+4e5d7fd")
    from amd_kernels import attention
    from amd_kernels.attention.rope_fp8_kv_insert_h64_d512_rot64 import (
        host as insert_host,
    )
    from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_d512_rot64 import (
        host as sparse_host,
    )

    ref = v41.reference_decode
    config = cache._config("cpu")
    spec = replace(
        config.component(cache.DeepseekV41Config),
        cache_format="v41_e4m3",
        num_attention_heads=64,
        max_query_tokens=1024,
    )
    config = replace(
        config, components=(spec,), max_bs=rows, max_resident_requests=rows
    )
    recipe = cache._recipe("cpu")
    recipe.attn_config = config
    pool = cache._pool(recipe, "cpu")
    q = torch.zeros(rows, 64, 512, dtype=torch.bfloat16)
    kv = torch.ones(rows, 512, dtype=torch.bfloat16)
    rope, inverse = torch.ones(1024, 64), torch.zeros(1024, 64)
    page = pool.swa(0)
    marker = page[1, 0, 0]

    def publish():
        marker.add_(1)

    def sparse(query, main, indptr, packed, *args):
        assert main.data_ptr() == page.data_ptr()
        assert indptr[-1] == rows - 1 and packed[0] == 64
        args[-1].fill_(10 + marker.item())

    monkeypatch.setattr(sparse_host, "_on_gfx950", lambda: True)
    monkeypatch.setattr(insert_host, "_on_gfx950", lambda: True)
    monkeypatch.setattr(attention, "rope_fp8_kv_insert", lambda *args: publish())
    monkeypatch.setattr(attention, "sparse_mla_decode", sparse)
    monkeypatch.setattr(dsv41, "swa_rope_scatter", lambda *args: publish())
    monkeypatch.setattr(dsv41, "new_attention_schedule", lambda: None)

    def rectangular(query, main, slots, lengths, *args):
        assert main.data_ptr() == page.data_ptr()
        assert slots is meta.swa_read_slots and lengths is meta.swa_read_lens
        assert args[-3] is meta.positions and args[-2] is inverse
        assert args[-1] is expected_query_rope
        if not selected.e4m3_mxfp8_output_served(rows, 64, 128, 0):
            return None
        return query, torch.tensor([20 + marker.item()])

    monkeypatch.setattr(dsv41, "selected_attention_rope_mxfp8", rectangular)
    monkeypatch.setattr(dsv41, "selected_attention_rope", lambda *args: q)

    def quantize(x, **kwargs):
        assert x.shape == (rows, 32768)
        assert kwargs == dict(
            granularity="token_group", group_size=32, scale_encoding="ue8m0"
        )
        return x, torch.tensor([30 + marker.item()])

    monkeypatch.setattr(quantization, "quantize_fp8", quantize)
    for force in (None, "0", "1", "product"):
        monkeypatch.setenv(ref.REGIONS.switch, "0" if force == "product" else "1")
        monkeypatch.setenv(ref.EP8_DECODE.switch, "1" if force == "product" else "0")
        if force == "product":
            force = "1"
        if force is None:
            monkeypatch.delenv(ref.RECTANGULAR.switch, raising=False)
        else:
            monkeypatch.setenv(ref.RECTANGULAR.switch, force)
        if ref.EP8_DECODE.forced():
            monkeypatch.delenv(ref.RECTANGULAR.switch, raising=False)
        backend = v41.DeepseekV41AttentionBackend(config, spec)
        monkeypatch.setenv(ref.EP8_DECODE.switch, "0")
        # A replay must keep the choice made at construction.
        monkeypatch.setenv(ref.RECTANGULAR.switch, "0" if force == "1" else "1")
        backend.set_cache_pool(pool)
        backend.init_cuda_graph_state(
            rows, max_tokens_per_req=1, overlap_schedule_depth=1
        )
        meta = backend.forward_decode_metadata = backend._decode_view(rows)
        meta.positions[:-1] = torch.arange(rows - 1)
        meta.swa_write_slots[:-1] = 64
        meta.swa_read_slots[:-1, 0] = 64
        meta.swa_read_lens[:-1] = 1

        def run(reference, *, query_rope, norm=None, wrong_rows=False):
            marker.zero_()
            if early:
                assert backend.write_decode_swa(
                    0,
                    kv,
                    meta.positions,
                    meta.request_indices,
                    v41.ForwardMode.DECODE,
                    swa_rope_cache=rope,
                    swa_norm_weight=None,
                    swa_norm_eps=0.0,
                )
            result = cache._decode_with_output_rope(
                backend,
                q,
                kv.clone() if wrong_rows else kv,
                sink=torch.zeros(64),
                out_rope=inverse,
                swa_rope_cache=rope,
                swa_norm_weight=norm,
                swa_norm_eps=1e-6,
                query_rope_cache=query_rope,
                reference_rope=rope if reference else None,
                mxfp8_out=True,
            )
            assert marker == 1 and not backend._prepared_swa_writes
            if isinstance(result, tuple):
                assert result[0].shape == q.shape
                return result[1].flatten()[0].item()
            assert result is q
            return None

        native = None if rows <= 128 else 21
        expected_query_rope = None
        if early:
            with pytest.raises(RuntimeError, match="wrote other SWA rows"):
                run(True, query_rope=None, wrong_rows=True)
        else:
            # Already rotated without an early write, or still awaiting norm.
            # Neither is eligible for the reference insert.
            assert run(True, query_rope=None) == native
            expected_query_rope = rope
            assert run(True, query_rope=rope, norm=torch.ones(512)) == native
        assert run(False, query_rope=expected_query_rope) == native
        if force == "1":
            # No sparse probe, insertion or packing, even below the blocker.
            with monkeypatch.context() as patch:
                patch.setattr(attention, "sparse_mla_decode_blocker", None)
                patch.setattr(ref, "ragged_slots", None)
                assert run(True, query_rope=expected_query_rope) == (
                    31 if rows <= 128 else 21
                )
        else:
            assert run(True, query_rope=expected_query_rope) == (
                11 if rows <= 768 else 21
            )


def test_reference_decode_attention_declines_before_insert(monkeypatch):
    import sys

    ref = v41.reference_decode
    events = []
    attn = SimpleNamespace(
        sparse_mla_decode_blocker=lambda *a, **kw: None,
        rope_fp8_kv_insert_blocker=lambda *a: None,
        rope_fp8_kv_insert=lambda *a: events.append("insert"),
        sparse_mla_decode=lambda *a: events.append("attention"),
    )
    monkeypatch.setitem(sys.modules, "amd_kernels.attention", attn)
    q = torch.zeros(1, 64, 512, dtype=torch.bfloat16)
    cache = torch.empty(2, 64, 512, dtype=torch.uint8)
    slots = torch.zeros(1, 128, dtype=torch.int32)
    lengths = torch.ones(1, dtype=torch.int32)
    pos = torch.zeros(1, dtype=torch.int64)
    kv = torch.ones(1, 512, dtype=torch.bfloat16)

    def run(destinations):
        return ref.sparse_attention(
            q,
            cache,
            slots,
            lengths,
            None,
            None,
            None,
            torch.zeros(64),
            512**-0.5,
            pos,
            torch.zeros(1, 64),
            True,
            insert=(kv, destinations),
        )

    assert run(pos.int()) is None
    assert events == []
    assert run(pos)[0].shape == q.shape
    assert events == ["insert", "attention"]


@pytest.mark.parametrize(
    "maximum,selected",
    [(1024, False), (1025, True), (32768, True), (32769, False)],
)
def test_reference_mixed_group_dispatch(monkeypatch, maximum, selected):
    layer = _bare_decoder_layer()
    counts = [0, 6, 12, 6, maximum, 0, 18, 6]
    ctx = SimpleNamespace(
        query_shard=None,
        all_decode_or_idle=False,
        global_num_tokens=counts,
        global_num_decodes=[0, 1, 2, 1, 0, 0, 3, 1],
        collective_num_tokens=None,
        collective_global_num_tokens=None,
    )

    class FFN:
        owns_ep_communication = use_gluon_petit = True
        use_mega_moe = False

        def forward_reference_mixed(self, mixed, rows, mask, limit, inputs):
            return ("mixed", limit)

        def __call__(self, rows, mask, total, limit, **kwargs):
            return ("petit", limit)

    layer.ffn = FFN()
    layer.decode_layer = object()
    layer.comm_manager = SimpleNamespace(
        mapping=v41.Mapping(
            rank=0,
            world_size=8,
            attn_tp_size=1,
            attn_dp_size=8,
            dense_tp_size=1,
            moe_ep_size=8,
        ),
        moe_tp_ep_group_scattered_num_tokens=lambda ctx: counts,
    )
    for n, mode in zip(
        counts[:5],
        [
            v41.ForwardMode.IDLE,
            v41.ForwardMode.DECODE,
            v41.ForwardMode.MIXED,
            v41.ForwardMode.DECODE,
            v41.ForwardMode.EXTEND,
        ],
        strict=True,
    ):
        ctx.forward_mode = mode
        x = torch.empty(n, 5120, device="meta", dtype=torch.bfloat16)

        def run():
            return layer._forward_ffn(x, None, ctx, defer_reduce=False, staging=None)

        layer.mixed_layer = None
        assert run() == ("petit", maximum)
        layer.mixed_layer = object()
        assert run() == ("mixed" if selected else "petit", maximum)
        with monkeypatch.context() as patch:
            patch.setattr(v41, "is_breakable_capture_active", lambda: True)
            assert run() == ("petit", maximum)
        ctx.all_decode_or_idle = True
        layer.decode_layer = None
        assert run() == ("petit", maximum)
        ctx.all_decode_or_idle = False


@pytest.mark.parametrize(
    "override",
    [
        {"all_decode_or_idle": True},
        {"global_num_tokens": None},
        {"global_num_tokens": [2048] * 7},
        {"global_num_tokens": [2048] * 7 + [-1]},
        {"global_num_decodes": None},
        {"global_num_decodes": [1] * 7},
        {"global_num_decodes": [0] * 8},
        {"global_num_decodes": [1] * 7 + [-1]},
        {"global_num_decodes": [1] * 7 + [2049]},
        {"query_shard": object()},
        {"collective_global_num_tokens": [6] * 8},
    ],
)
def test_reference_mixed_declines_unsupported_rounds(override):
    decision = v41.reference_mixed.mixed_maximum
    ctx = SimpleNamespace(
        query_shard=None,
        all_decode_or_idle=False,
        global_num_tokens=[2048] * 8,
        global_num_decodes=[1] * 8,
        collective_global_num_tokens=None,
    )
    assert decision(ctx, capturing=True) is None
    assert decision(ctx, capturing=False) == 2048
    vars(ctx).update(override)
    assert decision(ctx, capturing=False) is None


def test_reference_mixed_live_slots_empty_peer_and_shared(
    monkeypatch, reference_replay
):
    moe, placed, logical, x = reference_replay

    class Router:
        blocked = False

        def blocker(self, rows):
            return "fallback" if self.blocked else None

        def __call__(self, rows, factor, *, is_padding):
            return torch.full((len(rows), 2), factor / 2), logical.clone()

    class Exchange:
        empty_sources = 0

        def bind_layer(self, slot, bank):
            self.value = bank[slot]

        def forward(self, rows, scores, slots, *, max_tokens):
            assert max_tokens == 32768
            assert slots.dtype == torch.int32 and scores.dtype == torch.float32
            assert slots.shape == scores.shape == (len(rows), 2)
            if not len(rows):
                self.empty_sources += 1
                return rows
            assert torch.equal(current[0, slots[:2].long()], logical[:2])
            assert slots[2:].eq(-1).all() and scores[2:].eq(0).all()
            return rows * scores.sum(1, keepdim=True) * self.value

    router = Router()
    runtime = Exchange()
    bank = torch.tensor([2, 4])
    monkeypatch.setattr(
        moe, "_forward_shared_experts", lambda rows, *, x_quantized: rows * 3
    )
    for index, current in enumerate((_REPLICATED, torch.tensor([[3, 0, 1, 0, 2, 1]]))):
        mixed = v41.reference_mixed.MixedLayer(runtime, index, (bank,), router)
        placed.switch_layer(placed.prepare_layers((0,), current), 0)
        for blocked in (False, True):
            router.blocked = blocked
            for recording in (False, True):
                placed.physical_load.zero_()
                placed.load_rows.recording_enabled.fill_(recording)
                with placed.load_rows.local_replay(4, 2):
                    y = moe.forward_reference_mixed(mixed, x, None, 32768, None)
                assert y[:2].eq(3 + (1 if router.blocked else 1.5) * bank[index]).all()
                assert y[2:].eq(3).all()
                assert int(placed.physical_load.sum()) == (4 if recording else 0)
        assert moe.forward_reference_mixed(mixed, x[:0], None, 32768, None).shape == (
            0,
            256,
        )
        assert runtime.empty_sources == index + 1
