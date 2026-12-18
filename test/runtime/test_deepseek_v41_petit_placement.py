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


def _fused_remap(monkeypatch, moe, calls, fused=True):
    """Turn TOKENSPEED_DSV41_ROUTER_FUSED_REMAP on for ``moe`` as its build does
    (``fused``; else the default's route_remap, petit_route_remap), with a
    fake moe_topk that maps as moe_topk's route_remap does
    (dispatch_topk_ids_hashed) and records each call's route_remap; the routed
    path must then map nothing itself."""
    if fused:
        monkeypatch.setenv(v4.ROUTER_FUSED_REMAP_ENV, "1")
        assert v4.router_fused_remap_enabled()
        moe.router_fused_remap = True
    else:
        monkeypatch.delenv(v4.ROUTER_REMAP_LAUNCH_ENV, raising=False)
    moe.route_remap = v4.petit_route_remap(
        moe.static_dispatch, moe.replica_dispatch, fused_remap=fused
    )
    fake = _fake_moe_topk([])

    def moe_topk(*args, route_remap=None, **kwargs):
        calls.append(route_remap)
        weights, ids = fake(*args, **kwargs)
        if route_remap is not None:
            ids = dispatch_topk_ids_hashed(ids, *route_remap)
        return weights, ids

    def unused(*args, **kwargs):
        raise AssertionError("the routed path mapped the ids again")

    monkeypatch.setattr(v41, "moe_topk", moe_topk)
    monkeypatch.setattr(v4, "moe_topk", moe_topk)
    monkeypatch.setattr(v4, "dispatch_topk_ids_hashed", unused)
    monkeypatch.setattr(v4, "topk_ids_logical_to_physical", unused)


def test_v41_router_fused_remap_is_opt_in(monkeypatch):
    """TOKENSPEED_DSV41_ROUTER_FUSED_REMAP is off unless set to "1"."""
    monkeypatch.delenv(v4.ROUTER_FUSED_REMAP_ENV, raising=False)
    assert not v4.router_fused_remap_enabled()
    for value in ("0", "", "true", "2"):
        monkeypatch.setenv(v4.ROUTER_FUSED_REMAP_ENV, value)
        assert not v4.router_fused_remap_enabled()
    monkeypatch.setenv(v4.ROUTER_FUSED_REMAP_ENV, "1")
    assert v4.router_fused_remap_enabled()
    assert v4.DeepseekV4MoE.router_fused_remap is False
    assert v4.DeepseekV4MoE.route_remap is None


def test_v41_router_remap_launch_is_opt_in(monkeypatch):
    """TOKENSPEED_DSV41_ROUTER_REMAP_LAUNCH is off unless set to "1"."""
    monkeypatch.delenv(v4.ROUTER_REMAP_LAUNCH_ENV, raising=False)
    assert not v4.router_remap_launch_enabled()
    for value in ("0", "", "true", "2"):
        monkeypatch.setenv(v4.ROUTER_REMAP_LAUNCH_ENV, value)
        assert not v4.router_remap_launch_enabled()
    monkeypatch.setenv(v4.ROUTER_REMAP_LAUNCH_ENV, "1")
    assert v4.router_remap_launch_enabled()


@pytest.mark.parametrize(
    "physical_to_logical",
    [torch.tensor([[2, 3, 0, 1]]), torch.tensor([[0, 1, 0, 2, 1, 3]])],
    ids=["permutation", "replicas"],
)
@pytest.mark.parametrize("launch", [False, True], ids=["default", "remap-launch"])
@pytest.mark.parametrize("fused", [False, True], ids=["", "fused-switch"])
def test_v41_petit_route_remap_writes_replica_slots_in_the_topk_by_default(
    monkeypatch, physical_to_logical, launch, fused
):
    """By default a replicated Petit layer's top-k takes its replica tables
    (route_remap is the layer's replica_dispatch); a permutation, or
    TOKENSPEED_DSV41_ROUTER_REMAP_LAUNCH=1, keeps the mapping after the
    top-k (None); TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1 gives the placement's
    static_route_remap in every case, as before."""
    moe, _ = _petit_moe(monkeypatch, physical_to_logical, layer_index=5)
    if launch:
        monkeypatch.setenv(v4.ROUTER_REMAP_LAUNCH_ENV, "1")
    else:
        monkeypatch.delenv(v4.ROUTER_REMAP_LAUNCH_ENV, raising=False)
    remap = v4.petit_route_remap(
        moe.static_dispatch, moe.replica_dispatch, fused_remap=fused
    )
    if fused:
        expected = v4.static_route_remap(moe.static_dispatch, moe.replica_dispatch)
        assert remap[1] == expected[1]
        assert torch.equal(remap[0].replicas, expected[0].replicas)
        assert torch.equal(remap[0].num_replicas, expected[0].num_replicas)
    elif moe.replica_dispatch is None or launch:
        assert remap is None
    else:
        assert remap is moe.replica_dispatch


def test_v41_shared_expert_serial_is_opt_in(monkeypatch):
    """TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL is off unless set to "1"."""
    monkeypatch.delenv(v4.SHARED_EXPERT_SERIAL_ENV, raising=False)
    assert not v4.shared_expert_serial_enabled()
    for value in ("0", "", "true", "2"):
        monkeypatch.setenv(v4.SHARED_EXPERT_SERIAL_ENV, value)
        assert not v4.shared_expert_serial_enabled()
    monkeypatch.setenv(v4.SHARED_EXPERT_SERIAL_ENV, "1")
    assert v4.shared_expert_serial_enabled()
    assert v4.DeepseekV4MoE.shared_expert_serial is False


@pytest.mark.parametrize(
    "physical_to_logical,ep_rank",
    [
        # A permutation (its static map as a one-column table) ...
        (torch.tensor([[2, 3, 0, 1]]), 0),
        (torch.tensor([[1, 3, 0, 2]]), 1),
        # ... and replicas (the per-route replica choice), as in
        # test_v41_petit_spreads_a_replicated_experts_routes_per_route.
        (torch.tensor([[0, 1, 0, 2, 1, 3]]), 0),
        (torch.tensor([[0, 1, 0, 2, 1, 3]]), 2),
    ],
)
@pytest.mark.parametrize("rows", [0, 3, 16])
@pytest.mark.parametrize("fused", [True, False], ids=["fused-switch", "default"])
def test_v41_router_fused_remap_routes_the_same_slots(
    monkeypatch, physical_to_logical, ep_rank, rows, fused
):
    """Verify the router's own slot ids reach Petit bit for bit as before.

    With TOKENSPEED_DSV41_ROUTER_FUSED_REMAP the top-k writes the slots
    (moe_topk's route_remap: the layer's replica tables and salt, or the
    static map as a one-column view of the placement's table) and the routed
    path maps nothing; Petit receives the slot ids and weights the switch-off
    path gives, and each slot's routes are counted once.
    """
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    moe, placed = _petit_moe(
        monkeypatch, physical_to_logical, ep_rank=ep_rank, layer_index=5
    )
    moe.forward_normal(x, None, rows, rows)
    off_topk = moe.experts.calls[0]["topk_output"]
    off_load = placed.physical_load[0].clone()

    moe, placed = _petit_moe(
        monkeypatch, physical_to_logical, ep_rank=ep_rank, layer_index=5
    )
    if not fused and moe.replica_dispatch is None:
        # By default a permutation keeps the static map after the top-k.
        assert (
            v4.petit_route_remap(moe.static_dispatch, None, fused_remap=False) is None
        )
        return
    calls = []
    _fused_remap(monkeypatch, moe, calls, fused=fused)
    if moe.replica_dispatch is None:
        dispatch, salt = moe.route_remap
        slots = moe.static_dispatch.partial_logical_to_rank_dispatch_physical_map
        assert salt == 0 and dispatch.max_replicas == 1
        assert dispatch.replicas.data_ptr() == slots.data_ptr()
    else:
        assert moe.route_remap is moe.replica_dispatch
    moe.forward_normal(x, None, rows, rows)
    assert calls == [moe.route_remap]
    ((experts_kwargs),) = moe.experts.calls
    topk = experts_kwargs["topk_output"]
    assert topk.topk_ids.dtype == off_topk.topk_ids.dtype == torch.int32
    assert torch.equal(topk.topk_ids, off_topk.topk_ids)
    assert torch.equal(topk.topk_weights, off_topk.topk_weights)
    assert experts_kwargs["routing_prepared"] is None
    assert torch.equal(placed.physical_load[0], off_load)


class _ForkLog:
    """A StreamFork stand-in that logs its scope's entry and its branches."""

    def __init__(self, log):
        self.log = log

    @contextlib.contextmanager
    def scope(self, *, enable, overlap=True, fork_in_hip_graph=False):
        self.log.append("fork")
        yield self

    @contextlib.contextmanager
    def branch(self):
        self.log.append("branch")
        yield


@pytest.mark.parametrize("fused_remap", [False, True])
def test_v41_router_fused_remap_routes_before_the_shared_branch(
    monkeypatch, fused_remap
):
    """Verify where the router is issued against Petit's shared-expert fork.

    Off, the router's top-k precedes the fork, so a HIP graph's top-k has two
    successors, the shared expert's branch (issued first) and the routed
    path, and the routed path starts on another queue behind a cross-queue
    wait. On, the fork precedes the router and the router precedes the
    branch: the top-k's only successor is the routed path.
    """
    log = []
    moe, _ = _petit_moe(monkeypatch, torch.tensor([[0, 1, 0, 2, 1, 3]]))
    if fused_remap:
        _fused_remap(monkeypatch, moe, [])
    moe.experts.overlaps_shared_experts = True
    moe.stream_fork = _ForkLog(log)
    compute_topk = moe._compute_topk_output

    def logged_topk(*args, **kwargs):
        log.append("topk")
        return compute_topk(*args, **kwargs)

    def shared(hidden_states, ctx=None, comm_manager=None):
        log.append("shared")
        return None

    forward_routed = moe._forward_routed_experts

    def routed(*args, **kwargs):
        log.append("routed")
        return forward_routed(*args, **kwargs)

    monkeypatch.setattr(moe, "_compute_topk_output", logged_topk)
    monkeypatch.setattr(moe, "_forward_shared_experts", shared)
    monkeypatch.setattr(moe, "_forward_routed_experts", routed)
    moe.forward_normal(torch.randn(4, 256, dtype=torch.bfloat16), None, 4, 4)
    first = ["fork", "topk"] if fused_remap else ["topk", "fork"]
    assert log == first + ["branch", "shared", "routed"]


class _ScopeLog(_ForkLog):
    """A _ForkLog that also logs whether the scope forks."""

    @contextlib.contextmanager
    def scope(self, *, enable, overlap=True, fork_in_hip_graph=False):
        self.log.append(("fork", enable, fork_in_hip_graph))
        yield self


@pytest.mark.parametrize("fused_remap", [False, True])
@pytest.mark.parametrize("captured", [False, True])
def test_v41_shared_expert_serial_runs_after_the_routed_experts_unforked(
    monkeypatch, fused_remap, captured
):
    """TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1 on a Petit layer: the router,
    Petit and then the shared expert, with the scope's fork disabled (eager
    and under capture), with and without the fused remap; the sum equals the
    default forked order's."""
    outputs = {}
    for serial in (False, True):
        log = []
        moe, _ = _petit_moe(monkeypatch, torch.tensor([[0, 1, 0, 2, 1, 3]]))
        if fused_remap:
            _fused_remap(monkeypatch, moe, [])
        moe.experts.overlaps_shared_experts = True
        moe.shared_expert_serial = serial
        moe.stream_fork = _ScopeLog(log)
        monkeypatch.setattr(v4, "get_is_capture_mode", lambda: captured)
        compute_topk = moe._compute_topk_output

        def logged_topk(*args, **kwargs):
            log.append("topk")
            return compute_topk(*args, **kwargs)

        def shared(hidden_states, ctx=None, comm_manager=None):
            log.append("shared")
            return hidden_states * 3

        forward_routed = moe._forward_routed_experts

        def routed(*args, **kwargs):
            log.append("routed")
            return forward_routed(*args, **kwargs)

        monkeypatch.setattr(moe, "_compute_topk_output", logged_topk)
        monkeypatch.setattr(moe, "_forward_shared_experts", shared)
        monkeypatch.setattr(moe, "_forward_routed_experts", routed)
        torch.manual_seed(0)
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        outputs[serial] = moe.forward_normal(x, None, 4, 4)
        if serial:
            assert log == ["topk", ("fork", False, False), "routed", "branch", "shared"]
        else:
            forked = [("fork", True, True)]
            first = forked + ["topk"] if fused_remap else ["topk"] + forked
            assert log == first + ["branch", "shared", "routed"]
    torch.testing.assert_close(outputs[True], outputs[False], rtol=0, atol=0)


def test_v41_shared_join_main_is_on_unless_0(monkeypatch):
    """TOKENSPEED_DSV41_SHARED_JOIN_MAIN is on unless set to "0" (which
    restores the fork after the router); a layer that is not Petit's keeps
    the class's False."""
    monkeypatch.delenv(v4.SHARED_JOIN_MAIN_ENV, raising=False)
    assert v4.shared_join_main_enabled()
    for value in ("1", "", "true", "2"):
        monkeypatch.setenv(v4.SHARED_JOIN_MAIN_ENV, value)
        assert v4.shared_join_main_enabled()
    monkeypatch.setenv(v4.SHARED_JOIN_MAIN_ENV, "0")
    assert not v4.shared_join_main_enabled()
    assert v4.DeepseekV4MoE.shared_join_main is False


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("fused_remap", [False, True])
@pytest.mark.parametrize("captured", [False, True])
def test_v41_shared_join_main_forks_before_the_router(
    monkeypatch, captured, fused_remap, serial
):
    """TOKENSPEED_DSV41_SHARED_JOIN_MAIN (on by default) on a Petit layer: the
    fork's scope (enabled, forked in HIP graphs) opens before the router, the
    router's top-k is issued on main, then the shared expert's branch, then
    Petit, eager and under capture, as the fused remap orders them; with the
    switch at "0" the router runs before the fork (with the fused remap the
    order is unchanged); with TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1 nothing
    forks either way. The output equals the "0" path's bit for bit."""
    outputs = {}
    for join_main in (False, True):
        log = []
        moe, _ = _petit_moe(monkeypatch, torch.tensor([[0, 1, 0, 2, 1, 3]]))
        if fused_remap:
            _fused_remap(monkeypatch, moe, [])
        moe.experts.overlaps_shared_experts = True
        moe.shared_expert_serial = serial
        moe.shared_join_main = join_main
        moe.stream_fork = _ScopeLog(log)
        monkeypatch.setattr(v4, "get_is_capture_mode", lambda: captured)
        compute_topk = moe._compute_topk_output

        def logged_topk(*args, **kwargs):
            log.append("topk")
            return compute_topk(*args, **kwargs)

        def shared(hidden_states, ctx=None, comm_manager=None):
            log.append("shared")
            return hidden_states * 3

        forward_routed = moe._forward_routed_experts

        def routed(*args, **kwargs):
            log.append("routed")
            return forward_routed(*args, **kwargs)

        monkeypatch.setattr(moe, "_compute_topk_output", logged_topk)
        monkeypatch.setattr(moe, "_forward_shared_experts", shared)
        monkeypatch.setattr(moe, "_forward_routed_experts", routed)
        torch.manual_seed(0)
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        outputs[join_main] = moe.forward_normal(x, None, 4, 4)
        if serial:
            assert log == ["topk", ("fork", False, False), "routed", "branch", "shared"]
            continue
        forked = [("fork", True, True)]
        if join_main or fused_remap:
            assert log == forked + ["topk", "branch", "shared", "routed"]
        else:
            assert log == ["topk"] + forked + ["branch", "shared", "routed"]
    torch.testing.assert_close(outputs[True], outputs[False], rtol=0, atol=0)
    assert torch.equal(outputs[True], outputs[False])
