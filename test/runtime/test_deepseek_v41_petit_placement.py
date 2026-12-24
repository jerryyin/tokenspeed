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

import contextlib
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


@pytest.mark.parametrize(
    "physical_to_logical", [_REPLICATED, torch.tensor([[2, 3, 0, 1]])]
)
@pytest.mark.parametrize("ep_rank", [0, 1])
def test_v41_petit_eplb_routes_by_the_row_hash_and_counts_once(
    monkeypatch, physical_to_logical, ep_rank
):
    """Verify Petit under online EPLB gets MegaMoE's replica choice, counted.

    Petit has no routing stage of its own, so the layer maps the router's
    logical ids to the live placement's slots before Petit, with MegaMoE's
    per-row hash offset by the source rank, and counts each route once at
    its slot; Petit is called with the slot ids and no ``routing_prepared``.
    A permutation (R = 0) has one replica per expert: the hash picks it.
    """
    moe, placed = _petit_eplb_moe(monkeypatch, physical_to_logical, ep_rank)
    rows = 16
    moe.forward_normal(torch.randn(rows, 256, dtype=torch.bfloat16), None, rows, rows)

    ((experts_kwargs),) = moe.experts.calls
    topk = experts_kwargs["topk_output"]
    assert experts_kwargs["routing_prepared"] is None
    logical = torch.arange(rows * 2).view(rows, 2) % 4
    slots = topk.topk_ids.long()
    assert topk.topk_ids.dtype == torch.int32
    assert torch.equal(physical_to_logical[0][slots], logical)
    assert torch.equal(slots, _row_hash_slots(physical_to_logical, logical, ep_rank))
    if physical_to_logical.shape[1] == 6:
        # With two replicas the column is the parity of t + r (the multiplier
        # is odd); the fake router sends logical 0 from even rows only, so
        # this rank's routes of it land on one replica and the next rank's on
        # the other.
        held = {0: 0, 1: 2}[ep_rank]
        assert set(slots[logical == 0].tolist()) == {held}
    assert torch.equal(topk.topk_weights, torch.full((rows, 2), 0.5))
    assert torch.equal(
        placed.physical_load[0],
        torch.bincount(slots.flatten(), minlength=physical_to_logical.shape[1]),
    )


def test_v41_petit_eplb_counts_live_rows_only_and_clamps_filler_ids(monkeypatch):
    """Verify filler rows reach Petit with a real slot but are not counted.

    A padded replay's filler rows are not routes (``ExpertLoadRowMask``), and
    a non-finite filler row's router may still write ``n_routed_experts`` as
    its ids; the clamp before the routing launch gives it a slot Petit can
    hold (Petit dispatches only the live rows).
    """
    moe, placed = _petit_eplb_moe(monkeypatch, _REPLICATED)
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
    # Row 0 routes logical (0, 1) to slots (0, 1); the filler rows' clamped
    # id 3 has one slot, 5.
    assert slots.tolist() == [[0, 1], [5, 5], [5, 5], [5, 5]]
    assert placed.physical_load[0].tolist() == [1, 1, 0, 0, 0, 0]


def test_v41_petit_eplb_counts_only_inside_the_recording_window(monkeypatch):
    """Verify the device gate of a short window (W < N) gates Petit's counts."""
    moe, placed = _petit_eplb_moe(monkeypatch, _REPLICATED, windowed=True)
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


def test_v41_petit_eplb_follows_an_in_place_placement_switch(monkeypatch):
    """Verify the layer reads the live tables: a switch reaches the next forward.

    The rebalance rewrites the placement's rows in place
    (``ExpertLocationMetadata.switch_layer``) after moving the slots' bytes;
    the layer built at the first placement must route by the second without
    being rebuilt, as a captured graph replays it.
    """
    moe, placed = _petit_eplb_moe(monkeypatch, _REPLICATED)
    new_map = torch.tensor([[3, 0, 1, 0, 2, 1]])
    prepared = placed.prepare_layers((0,), new_map)
    placed.switch_layer(prepared, 0)
    rows = 8
    moe.forward_normal(torch.randn(rows, 256, dtype=torch.bfloat16), None, rows, rows)
    ((experts_kwargs),) = moe.experts.calls
    slots = experts_kwargs["topk_output"].topk_ids.long()
    logical = torch.arange(rows * 2).view(rows, 2) % 4
    assert torch.equal(new_map[0][slots], logical)
    assert torch.equal(slots, _row_hash_slots(new_map, logical, 0))


def _petit_eplb_route_hash_moe(
    monkeypatch, physical_to_logical, ep_rank=0, windowed=False, layer_index=0
):
    """``_petit_eplb_moe`` with TOKENSPEED_PETIT_EPLB_ROUTE_HASH=1's routing."""
    moe, placed = _petit_eplb_moe(monkeypatch, physical_to_logical, ep_rank, windowed)
    moe.eplb_route_hash = v4.petit_eplb_route_hash(
        *moe.eplb_routing, layer_index=layer_index
    )

    def per_row(*args, **kwargs):
        raise AssertionError("the per-row routing launch ran under the switch")

    monkeypatch.setattr(v4, "dispatch_topk_ids_eplb", per_row)
    return moe, placed


def _live_route_hash_slots(placed, logical, layer_index, ep_rank):
    """The per-route hash's slot of each route over the placement's live tables."""
    dispatch = ExpertDispatch(
        placed.logical_to_all_physical_map[0].clone(),
        placed.logical_to_all_physical_map_num_valid[0].clone(),
    )
    salt = replica_hash_salt(layer_index, ep_rank)
    return dispatch_topk_ids_hashed(logical.to(torch.int32), dispatch, salt).long()


def _built_eplb_layer(monkeypatch, *, route_hash, petit=True, eplb=True, ep_rank=1):
    """A V4.1 MoE layer built by ``DeepseekV4MoE.__init__`` over a placement.

    The gate, top-k, experts and quantization are stand-ins (as
    ``test_deepseek_v4_config``'s construction test has them), so only the
    placement's routing is built: under ``--enable-eplb`` (``eplb``) or a
    static placement, on Gluon Petit (``petit``) or MegaMoE. ``route_hash``
    is TOKENSPEED_PETIT_EPLB_ROUTE_HASH's value (None: unset).
    """
    placed = _placement(_REPLICATED.clone(), ep_rank, (0, 0, 0), local_rows=True)
    placed.reserve_load_rows(16)
    if route_hash is None:
        monkeypatch.delenv("TOKENSPEED_PETIT_EPLB_ROUTE_HASH", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_PETIT_EPLB_ROUTE_HASH", route_hash)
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


@pytest.mark.parametrize("value", [None, "0", "false", "1", "true"])
def test_v41_petit_eplb_route_hash_is_read_when_the_layer_is_built(monkeypatch, value):
    """TOKENSPEED_PETIT_EPLB_ROUTE_HASH is off unless set (EnvBool, read by
    ``DeepseekV4MoE.__init__``). On, a Gluon Petit layer under online EPLB
    holds views of its ``EplbDispatch``'s live tables, its own layer's and
    rank's salt and its placement's counters and row mask; off, it keeps
    main's per-row routing (``eplb_route_hash`` None)."""
    assert v4.DeepseekV4MoE.eplb_route_hash is None
    moe, placed = _built_eplb_layer(monkeypatch, route_hash=value)
    dispatch, row_mask = moe.eplb_routing
    if value not in ("1", "true"):
        assert moe.eplb_route_hash is None
        return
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
    """The switch leaves MegaMoE (its own staging launch routes) and a static
    placement (``petit_replica_dispatch`` already hashes per route) alone."""
    moe, _ = _built_eplb_layer(monkeypatch, route_hash="1", petit=petit, eplb=eplb)
    assert moe.eplb_route_hash is None
    assert (moe.eplb_routing is not None) == eplb


@pytest.mark.parametrize(
    "physical_to_logical", [_REPLICATED, torch.tensor([[2, 3, 0, 1]])]
)
@pytest.mark.parametrize("ep_rank", [0, 1])
def test_v41_petit_eplb_route_hash_routes_per_route_and_counts_once(
    monkeypatch, physical_to_logical, ep_rank
):
    """Verify TOKENSPEED_PETIT_EPLB_ROUTE_HASH=1 under online EPLB: each route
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
    """Verify the switch's routing reads the live tables: a rebalance's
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
    counters and the target layer into the target's, under the switch."""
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


@pytest.mark.parametrize("route_hash", [False, True])
def test_v41_petit_eplb_warms_the_per_row_launch_only_when_it_routes(
    monkeypatch, route_hash
):
    """The per-row routing launch is warmed for main's choice only; under
    the switch it never runs, so it is not compiled at startup."""
    builder = _petit_eplb_route_hash_moe if route_hash else _petit_eplb_moe
    moe, _ = builder(monkeypatch, _REPLICATED)
    warmed = []
    monkeypatch.setattr(
        v4, "warmup_dispatch_topk_ids_eplb", lambda *a: warmed.append(a)
    )
    moe.warmup()
    assert len(warmed) == (0 if route_hash else 1)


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


class _ScopeLog:
    """A StreamFork stand-in logging its scope's entry (whether it forks, and
    whether it forks under a HIP graph) and its branches."""

    def __init__(self, log):
        self.log = log

    @contextlib.contextmanager
    def scope(self, *, enable, overlap=True, fork_in_hip_graph=False):
        self.log.append(("fork", enable, fork_in_hip_graph))
        yield self

    @contextlib.contextmanager
    def branch(self):
        self.log.append("branch")
        yield

    def join(self):
        pass


class _LoggedExperts:
    """Logs Petit's call into ``log``, then runs the recorded experts."""

    def __init__(self, experts, log):
        self._experts = experts
        self._log = log

    def __getattr__(self, name):
        return getattr(self._experts, name)

    def __call__(self, **kwargs):
        self._log.append("petit")
        return self._experts(**kwargs)


def test_v41_shared_join_main_is_opt_in(monkeypatch):
    """TOKENSPEED_DSV41_SHARED_JOIN_MAIN is off unless set to "1"."""
    monkeypatch.delenv(v4.SHARED_JOIN_MAIN_ENV, raising=False)
    assert not v4.shared_join_main_enabled()
    for value in ("0", "", "true", "2"):
        monkeypatch.setenv(v4.SHARED_JOIN_MAIN_ENV, value)
        assert not v4.shared_join_main_enabled()
    monkeypatch.setenv(v4.SHARED_JOIN_MAIN_ENV, "1")
    assert v4.shared_join_main_enabled()
    assert v4.DeepseekV4MoE.shared_join_main is False


@pytest.mark.parametrize("replicas", [False, True])
@pytest.mark.parametrize("captured", [False, True])
def test_v41_shared_join_main_forks_before_the_router(monkeypatch, captured, replicas):
    """TOKENSPEED_DSV41_SHARED_JOIN_MAIN=1 on a Petit layer: the fork's scope
    (enabled, forked in HIP graphs) opens before the router, the router's
    top-k is issued on main, then the shared expert's branch, then the routed
    path, whose placement routing launch (with replicas, the per-route hashed
    replica choice) stays right before Petit, eager and under capture. Off,
    main's order: the top-k, then the fork. The output equals the default
    path's bit for bit."""
    physical_to_logical = (
        torch.tensor([[0, 1, 0, 2, 1, 3]]) if replicas else torch.tensor([[2, 3, 0, 1]])
    )
    outputs = {}
    hashed = v4.dispatch_topk_ids_hashed
    for join_main in (False, True):
        log = []
        moe, _ = _petit_moe(monkeypatch, physical_to_logical)
        assert (moe.replica_dispatch is not None) == replicas
        moe.experts = _LoggedExperts(moe.experts, log)
        moe.experts.overlaps_shared_experts = True
        moe.shared_join_main = join_main
        moe.stream_fork = _ScopeLog(log)
        monkeypatch.setattr(v4, "get_is_capture_mode", lambda: captured)
        compute_topk = moe._compute_topk_output

        def logged_topk(*args, **kwargs):
            log.append("topk")
            return compute_topk(*args, **kwargs)

        def shared(hidden_states, *args):
            log.append("shared")
            return hidden_states * 3

        def logged_hashed(*args, **kwargs):
            log.append("route")
            return hashed(*args, **kwargs)

        monkeypatch.setattr(moe, "_compute_topk_output", logged_topk)
        monkeypatch.setattr(moe, "_forward_shared_experts", shared)
        monkeypatch.setattr(v4, "dispatch_topk_ids_hashed", logged_hashed)
        torch.manual_seed(0)
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        outputs[join_main] = moe.forward_normal(x, None, 4, 4)
        forked = [("fork", True, True)]
        routed = (["route"] if replicas else []) + ["petit"]
        if join_main:
            assert log == forked + ["topk", "branch", "shared"] + routed
        else:
            assert log == ["topk"] + forked + ["branch", "shared"] + routed
    assert torch.equal(outputs[True], outputs[False])


def test_v41_shared_join_main_leaves_other_backends_alone(monkeypatch):
    """The switch acts on Gluon Petit layers only: a layer whose experts do
    not overlap the shared expert keeps its own order."""
    log = []
    moe, _ = _petit_moe(monkeypatch, torch.tensor([[2, 3, 0, 1]]))
    moe.experts = _LoggedExperts(moe.experts, log)
    moe.experts.overlaps_shared_experts = False
    moe.shared_join_main = True
    moe.stream_fork = _ScopeLog(log)
    monkeypatch.setattr(v4, "get_is_capture_mode", lambda: False)
    compute_topk = moe._compute_topk_output
    monkeypatch.setattr(
        moe,
        "_compute_topk_output",
        lambda *a, **k: (log.append("topk"), compute_topk(*a, **k))[1],
    )
    moe.forward_normal(torch.randn(4, 256, dtype=torch.bfloat16), None, 4, 4)
    # The shared expert's (empty) branch after the routed experts, unforked.
    assert log == ["topk", ("fork", False, False), "petit", "branch"]
