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

"""The expert location updater: staging, copy order, table switch, gloo P2P.

Weights are CPU tensors whose values encode ``(layer, logical expert)``, so
after an update every slot must hold its new expert's encoding and the
routing tables must read the new rows. The multi-process test applies a plan
across four gloo ranks on two "nodes" with ``batch_isend_irecv``.
"""

from __future__ import annotations

from datetime import timedelta
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.moe import expert_location
from tokenspeed.runtime.moe.expert_location import ExpertLocationMetadata
from tokenspeed.runtime.moe.expert_location_updater import ExpertLocationUpdater
from tokenspeed.runtime.moe.expert_rebalance import plan_slot_moves

NUM_LAYERS = 2


def _encode(layer: int, logical: int, shape, dtype=torch.float32) -> torch.Tensor:
    return torch.full(shape, float(100 * layer + logical), dtype=dtype)


def _weights(placement: ExpertLocationMetadata) -> dict[int, list[torch.Tensor]]:
    """Per layer: a 3-D weight, a 2-D weight and a per-slot scale, slot-major."""
    num_local = placement.num_local_physical_experts
    weights = {}
    for layer in range(placement.num_layers):
        logical = placement.local_slot_logical_experts(layer, placement.ep_rank)
        weights[layer] = [
            torch.stack([_encode(layer, e, (2, 3)) for e in logical]),
            torch.stack([_encode(layer, e, (4,), torch.bfloat16) for e in logical]),
            torch.stack([_encode(layer, e, ()) for e in logical]),
        ]
        assert all(t.shape[0] == num_local for t in weights[layer])
    return weights


def _assert_slots_hold(weights, placement, new_map):
    num_local = placement.num_local_physical_experts
    first = placement.ep_rank * num_local
    for layer, tensors in weights.items():
        for slot in range(num_local):
            logical = int(new_map[layer, first + slot])
            for tensor in tensors:
                assert torch.equal(
                    tensor[slot],
                    _encode(layer, logical, tensor[slot].shape, tensor.dtype),
                ), (layer, slot, logical)
        assert placement.local_slot_logical_experts(layer, placement.ep_rank) == [
            int(v) for v in new_map[layer, first : first + num_local]
        ]


def _placement(old_map, ep_rank, ep_rank_nodes, *, local_rows=False, windowed=False):
    placement = ExpertLocationMetadata.from_physical_to_logical_map(
        old_map,
        int(old_map.max()) + 1,
        ep_size=len(ep_rank_nodes),
        ep_rank=ep_rank,
        ep_rank_nodes=ep_rank_nodes,
    )
    placement.enable_load_recording(
        Mapping(
            rank=ep_rank, world_size=len(ep_rank_nodes), moe_ep_size=len(ep_rank_nodes)
        ),
        local_rows=local_rows,
        windowed=windowed,
    )
    return placement


def _single_layer_updater(placement, tensors, group=None):
    return ExpertLocationUpdater(
        placement,
        {0: tensors},
        process_group=group,
        peer_ranks=range(placement.ep_size),
        ep_rank=placement.ep_rank,
        all_to_all_ep=True,
        num_groups=None,
        num_nodes=1,
    )


def _moves(old_map, new_map, placement):
    return {
        layer: plan_slot_moves(
            old_map[layer],
            new_map[layer],
            ep_rank=placement.ep_rank,
            ep_rank_nodes=placement.ep_rank_nodes,
            num_local=placement.num_local_physical_experts,
        )
        for layer in range(placement.num_layers)
    }


# ----------------------------------------------------------------------
# Single rank: same-GPU cycles, free-riders, tables after weights, staging.
# ----------------------------------------------------------------------


def test_local_moves_keep_cycles_intact_and_switch_tables_after_weights():
    # One rank, four experts on six slots: layer 0 rotates experts 0 -> 2 ->
    # 1 -> 0 through their slots (a cycle) and gives expert 0 two more
    # replicas; layer 1 is untouched.
    old_map = torch.tensor([[0, 1, 2, 3, 0, 1], [0, 1, 2, 3, 0, 1]])
    new_map = torch.tensor([[1, 2, 0, 0, 3, 0], [0, 1, 2, 3, 0, 1]])
    placement = _placement(old_map, 0, (0,))
    weights = _weights(placement)
    order: list = []
    real_switch = placement.switch_layer

    def spy_switch(prepared, index):
        order.append(("tables", (prepared.layer_ids[index],), weights[0][2].tolist()))
        real_switch(prepared, index)

    updater = ExpertLocationUpdater(
        placement,
        weights,
        process_group=mock.Mock(name="pg"),
        peer_ranks=(0,),
        ep_rank=0,
        all_to_all_ep=False,
        num_groups=None,
        num_nodes=1,
    )
    assert updater.specs.num_local_physical_experts == 6
    assert updater.staging_bytes == 6 * (2 * 3 * 4 + 4 * 2 + 4)
    moves = _moves(old_map, new_map, placement)
    assert moves[0].local_copy == ((0, 1), (1, 2), (2, 0), (3, 0), (4, 3), (5, 0))
    assert moves[0].recv == () and moves[0].free_rider == ()
    assert moves[1].is_empty
    with mock.patch.object(
        dist, "batch_isend_irecv", side_effect=AssertionError("no P2P on one rank")
    ):
        with mock.patch.object(placement, "switch_layer", spy_switch):
            updater.apply((0, 1), new_map, moves)
    _assert_slots_hold(weights, placement, new_map)
    # The table switch of layer 0 ran after its slots held the new experts.
    assert order[0][:2] == ("tables", (0,))
    assert order[0][2] == [1.0, 2.0, 0.0, 0.0, 3.0, 0.0]
    assert order[1][:2] == ("tables", (1,))
    assert placement.logical_to_all_physical(0, 0) == [2, 3, 5]
    assert placement.logical_to_all_physical(1, 0) == [0, 4]
    # Load counters are not part of the move.
    assert placement.physical_load.shape == (2, 6)


def test_one_chunk_prepares_its_rows_once_and_switches_per_layer():
    """The host-side derivation (inverse rows and, under all-to-all EP, this
    rank's static dispatch rows) runs once per chunk over the chunk's layers
    only; each layer then switches with device copies after its weights."""
    old_map = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0], [0, 1, 2, 3]])
    new_map = torch.tensor([[1, 0, 2, 3], [3, 2, 0, 1], [0, 1, 2, 3]])
    placement = _placement(old_map, 0, (0, 0))
    static_map = placement.rank_dispatch_map()  # all-to-all EP materializes it
    weights = _weights(placement)
    updater = ExpertLocationUpdater(
        placement,
        weights,
        process_group=mock.Mock(name="pg"),
        peer_ranks=(0, 1),
        ep_rank=0,
        all_to_all_ep=True,
        num_groups=None,
        num_nodes=1,
    )
    moves = _moves(old_map, new_map, placement)
    calls: list = []
    real_compute = expert_location.compute_logical_to_rank_dispatch_physical_map

    def spy_compute(*, logical_to_all_physical_map, **kwargs):
        calls.append(tuple(logical_to_all_physical_map.shape))
        return real_compute(
            logical_to_all_physical_map=logical_to_all_physical_map, **kwargs
        )

    with (
        mock.patch.object(
            dist, "batch_isend_irecv", side_effect=AssertionError("no P2P here")
        ),
        mock.patch.object(
            expert_location,
            "compute_logical_to_rank_dispatch_physical_map",
            spy_compute,
        ),
        mock.patch.object(
            placement, "switch_layer", wraps=placement.switch_layer
        ) as switch,
    ):
        updater.apply((0, 1), new_map[:2], {k: moves[k] for k in (0, 1)})
    # One derivation for the two-layer chunk, over those two layers' rows.
    assert calls == [(2, 4, placement.logical_to_all_physical_map.shape[-1])]
    assert [c.args[1] for c in switch.call_args_list] == [0, 1]
    _assert_slots_hold(weights, placement, new_map)
    # The static map switched in place for the chunk's layers only.
    assert placement.rank_dispatch_map() is static_map
    # Every expert has one replica, so the map is the inverse of each row.
    assert static_map[0].tolist() == [1, 0, 2, 3]
    assert static_map[1].tolist() == [2, 3, 1, 0]
    assert static_map[2].tolist() == [0, 1, 2, 3]


def test_updater_rejects_mismatched_slot_tensors():
    old_map = torch.tensor([[0, 1, 2, 3]])
    placement = _placement(old_map, 0, (0, 0))
    good = {0: [torch.zeros(2, 3)]}
    kwargs = dict(
        process_group=mock.Mock(),
        peer_ranks=(0, 1),
        ep_rank=0,
        all_to_all_ep=False,
        num_groups=None,
        num_nodes=1,
    )
    ExpertLocationUpdater(placement, good, **kwargs)
    with pytest.raises(ValueError, match="one row per local slot"):
        ExpertLocationUpdater(placement, {0: [torch.zeros(3, 3)]}, **kwargs)
    with pytest.raises(ValueError, match="not contiguous"):
        ExpertLocationUpdater(placement, {0: [torch.zeros(3, 2).t()]}, **kwargs)
    with pytest.raises(ValueError, match="no routed expert weights"):
        ExpertLocationUpdater(placement, {}, **kwargs)
    with pytest.raises(ValueError, match="does not match"):
        ExpertLocationUpdater(placement, good, **{**kwargs, "peer_ranks": (0,)})
    two_layers = _placement(torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]), 0, (0, 0))
    with pytest.raises(ValueError, match="differ in layout"):
        ExpertLocationUpdater(
            two_layers, {0: [torch.zeros(2, 3)], 1: [torch.zeros(2, 4)]}, **kwargs
        )
    with pytest.raises(ValueError, match="outside"):
        ExpertLocationUpdater(two_layers, {0: good[0], 5: good[0]}, **kwargs)


# ----------------------------------------------------------------------
# Four gloo ranks on two nodes: P2P receives land in staging, sends pair.
# ----------------------------------------------------------------------

#              rank 0 (node 0) | rank 1 (node 0) | rank 2 (node 1) | rank 3 (node 1)
_OLD = torch.tensor(
    [
        [0, 1, 2] + [3, 4, 5] + [6, 7, 0] + [1, 2, 3],
        [5, 4, 3] + [2, 1, 0] + [7, 6, 5] + [4, 3, 2],
    ]
)
# Layer 0: rank 0 takes 7 from the other node, rank 1 swaps two slots, rank
# 2 replicates 6 locally, rank 3 takes 5 cross-node and free-rides a copy.
# Layer 1: rank 0 takes 0 from its node peer, rank 2 takes 1 cross-node plus
# a free-rider, rank 3 takes 6 from its node peer.
_NEW = torch.tensor(
    [
        [0, 7, 2] + [4, 3, 5] + [6, 6, 0] + [1, 5, 5],
        [5, 4, 0] + [2, 1, 0] + [7, 1, 1] + [4, 3, 6],
    ]
)
_NODES = (0, 0, 1, 1)


def _worker(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        group = dist.new_group(list(range(4)), backend="gloo")
        placement = _placement(_OLD, rank, _NODES)
        weights = _weights(placement)
        updater = ExpertLocationUpdater(
            placement,
            weights,
            process_group=group,
            peer_ranks=(0, 1, 2, 3),
            ep_rank=rank,
            all_to_all_ep=True,
            num_groups=None,
            num_nodes=2,
        )
        updater.prewarm()
        moves = _moves(_OLD, _NEW, placement)
        # Two chunks of one layer each, like the controller issues them.
        updater.apply((0,), _NEW[0:1], moves)
        updater.apply((1,), _NEW[1:2], moves)
        _assert_slots_hold(weights, placement, _NEW)
        assert torch.equal(placement.physical_to_logical_map_cpu, _NEW)
        assert torch.equal(placement.physical_to_logical_map, _NEW.to(torch.int64))
        # Every rank's replica table reads the same, from the same rows.
        for layer in range(NUM_LAYERS):
            for logical in range(8):
                expected = [p for p in range(12) if int(_NEW[layer, p]) == logical]
                assert placement.logical_to_all_physical(layer, logical) == expected
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_four_gloo_ranks_apply_the_plan_with_batch_isend_irecv(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4, join=True)


# ----------------------------------------------------------------------
# Four gloo ranks moving Gluon Petit's repacked DeepSeek V4.1 Flash slots.
# ----------------------------------------------------------------------

# Gluon Petit's DeepSeek V4.1 Flash slot (``_GluonPetitState.slot_tensors``):
# gate/up codes, their E8M0 scales, down codes, their scales; uint8 bytes.
PETIT_SLOT_SHAPES = ((5120, 2560), (5120, 160), (5120, 1280), (5120, 80))
PETIT_SLOT_BYTES = 20_889_600


def _petit_slot_bytes(layer: int, logical: int, shape) -> torch.Tensor:
    """Bytes no other (layer, expert) slot holds at any position of a tensor."""
    code = torch.arange(shape[0] * shape[1], dtype=torch.int32).view(shape)
    return ((code * 131 + 17 * logical + 101 * layer) % 251).to(torch.uint8)


def _petit_state(placement: ExpertLocationMetadata, layer: int):
    """A layer's Petit state whose slots hold its placement's experts' bytes."""
    from tokenspeed_kernel.ops.moe.gluon import _GluonPetitState

    logical = placement.local_slot_logical_experts(layer, placement.ep_rank)
    w13, s13, w2, s2 = (
        torch.stack([_petit_slot_bytes(layer, e, shape) for e in logical])
        for shape in PETIT_SLOT_SHAPES
    )
    return _GluonPetitState(
        profile=None,
        w13_weight=w13,
        w2_weight=w2,
        w13_scale=s13,
        w2_scale=s2,
        w13_bias=None,
        w2_bias=None,
    )


def _petit_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=120),
    )
    try:
        group = dist.new_group(list(range(4)), backend="gloo")
        placement = _placement(_OLD, rank, _NODES)
        states = {layer: _petit_state(placement, layer) for layer in range(2)}
        weights = {layer: state.slot_tensors() for layer, state in states.items()}
        live = {
            layer: [t.data_ptr() for t in tensors] for layer, tensors in weights.items()
        }
        updater = ExpertLocationUpdater(
            placement,
            weights,
            process_group=group,
            peer_ranks=(0, 1, 2, 3),
            ep_rank=rank,
            all_to_all_ep=True,
            num_groups=None,
            num_nodes=2,
        )
        # The staging buffer is one layer of Petit slots.
        assert updater.staging_bytes == 3 * PETIT_SLOT_BYTES
        updater.prewarm()
        moves = _moves(_OLD, _NEW, placement)
        updater.apply((0,), _NEW[0:1], moves)
        updater.apply((1,), _NEW[1:2], moves)
        first = rank * 3
        for layer, state in states.items():
            # The bytes moved in place: the launches' pointers still hold them.
            tensors = state.slot_tensors()
            assert [t.data_ptr() for t in tensors] == live[layer]
            for slot in range(3):
                logical = int(_NEW[layer, first + slot])
                for tensor, shape in zip(tensors, PETIT_SLOT_SHAPES):
                    assert torch.equal(
                        tensor[slot], _petit_slot_bytes(layer, logical, shape)
                    ), (rank, layer, slot, logical)
        assert torch.equal(placement.physical_to_logical_map_cpu, _NEW)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_four_gloo_ranks_move_gluon_petit_slots_bit_for_bit(tmp_path):
    """The mover takes Gluon Petit's repacked tensors as they are.

    Each slot of Petit's four DeepSeek V4.1 Flash tensors is 20,889,600
    contiguous bytes that depend on its expert alone, so the same plan as
    above (P2P within and across nodes, same-GPU swaps, free-riders) leaves
    every slot holding its new expert's bytes bit for bit, in the tensors the
    launches already point at.
    """
    assert sum(rows * cols for rows, cols in PETIT_SLOT_SHAPES) == PETIT_SLOT_BYTES
    mp.spawn(
        _petit_worker,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=4,
        join=True,
    )


# ----------------------------------------------------------------------
# The cost lines: each applied chunk's slots, bytes and milliseconds, and its
# layers' balance in the snapshot and under the committed rows.
# ----------------------------------------------------------------------


def test_busiest_over_mean_and_the_expected_split_over_replicas():
    from tokenspeed.runtime.moe.expert_location_updater import (
        busiest_over_mean,
        expected_rank_load,
    )

    # Two ranks of three slots: expert 0 has two replicas, one a rank.
    rows = torch.tensor([[0, 1, 2, 0, 3, 4]])
    logical = torch.tensor([[60, 10, 20, 30, 0]])
    load = expected_rank_load(logical, rows, 2)
    assert load.tolist() == [[60.0, 60.0]]
    assert busiest_over_mean(load) == [1.0]
    ratios = busiest_over_mean(torch.tensor([[3, 1], [0, 0]]))
    assert ratios[0] == 1.5 and ratios[1] != ratios[1]  # nan: no load


def _snapshot(physical, logical, by_kind=None):
    from tokenspeed.runtime.moe.expert_location import ExpertLoadSnapshot

    physical, logical = torch.tensor(physical), torch.tensor(logical)
    return ExpertLoadSnapshot(
        physical_count=physical,
        physical_to_logical_map=torch.zeros_like(physical),
        logical_count=logical,
        physical_count_by_step_kind=(
            None if by_kind is None else torch.tensor(by_kind[0])
        ),
        logical_count_by_step_kind=(
            None if by_kind is None else torch.tensor(by_kind[1])
        ),
    )


def test_a_chunk_logs_its_cost_and_its_layers_balance_by_step_kind(caplog):
    """One rank of two (the other's counts are this rank's: replicated-input
    EP, no reduction): the cost line counts the chunk's slots and bytes and
    carries the apply's milliseconds; the balance line has per layer the
    busiest rank over the mean, observed in the snapshot and expected under
    the committed rows, in total and per step kind."""
    import logging

    old_map = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    new_map = torch.tensor([[0, 3, 2, 1], [1, 0, 2, 3]])
    placement = _placement(old_map, 0, (0, 0))
    weights = _weights(placement)
    updater = ExpertLocationUpdater(
        placement,
        weights,
        process_group=mock.Mock(name="pg"),
        peer_ranks=(0, 1),
        ep_rank=0,
        all_to_all_ep=False,
        num_groups=None,
        num_nodes=1,
    )
    slot = 2 * 3 * 4 + 4 * 2 + 4
    assert updater.slot_bytes == slot
    # Decode loads experts 0 and 1 (rank 0), prefill 3 (rank 1).
    decode = [[40, 40, 10, 10], [40, 40, 10, 10]]
    prefill = [[0, 0, 10, 70], [0, 0, 10, 70]]
    total = [[a + b for a, b in zip(x, y)] for x, y in zip(decode, prefill)]
    snapshot = _snapshot(total, total, by_kind=([decode, prefill], [decode, prefill]))
    with caplog.at_level(
        logging.INFO, logger="tokenspeed.runtime.moe.expert_location_updater"
    ):
        updater.note_snapshot(snapshot, model="target")
        moves = _moves(old_map, new_map, placement)
        updater.log_chunk(
            (0, 1),
            new_map,
            moves,
            model="target",
            started="2026-12-24T03:00:00.000001+00:00",
            host_ms=12.5,
            device_ms=None,
        )
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0].startswith(
        "Expert rebalance 1 target snapshot: EP rank 0 counted 360 routes "
        "(decode 200, prefill 160); load the group's (every rank counts every token)"
    )
    received = sum(len(m.recv) for m in moves.values())
    sent = sum(len(m.send) for m in moves.values())
    same = sum(len(m.local_copy) for m in moves.values())
    free = sum(len(m.free_rider) for m in moves.values())
    assert (received, sent, same, free) == (1, 1, 2, 0)
    assert lines[1] == (
        f"Expert rebalance 1 target chunk 1 layers 0,1: EP rank 0 received {received} "
        f"slots, sent {sent}, same-GPU {same}, free-riders {free}; wrote "
        f"{(received + same + free) * slot} bytes, sent {sent * slot} bytes ({slot} a "
        "slot); apply 12.500 ms host, - ms device; started 2026-12-24T03:00:00.000001+00:00"
    )
    # Observed: rank 0 holds experts 0, 1 in both layers (decode 80 of 100,
    # prefill 0 of 80, total 80 of 180). Expected: layer 0 pairs expert 0
    # with 3 and 2 with 1 (decode 50 / 50, prefill 70 / 10, total 120 / 60);
    # layer 1 keeps 0 and 1 on rank 0.
    assert lines[2] == (
        "Expert rebalance 1 target chunk 1 balance, busiest/mean per layer 0,1: "
        "observed total 1.1111,1.1111; expected total 1.3333,1.1111; "
        "observed decode 1.6000,1.6000; expected decode 1.0000,1.6000; "
        "observed prefill 2.0000,2.0000; expected prefill 1.7500,2.0000"
    )


def _cost_worker(rank, rendezvous, out):
    import logging

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        group = dist.new_group(list(range(4)), backend="gloo")
        cpu_group = dist.new_group(list(range(4)), backend="gloo")
        placement = _placement(_OLD, rank, _NODES)
        weights = _weights(placement)
        updater = ExpertLocationUpdater(
            placement,
            weights,
            process_group=group,
            peer_ranks=(0, 1, 2, 3),
            ep_rank=rank,
            all_to_all_ep=True,
            num_groups=None,
            num_nodes=2,
            cpu_group=cpu_group,
        )
        records: list[str] = []
        handler = logging.Handler()
        handler.emit = lambda record: records.append(record.getMessage())
        log = logging.getLogger("tokenspeed.runtime.moe.expert_location_updater")
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        # Each rank counted its own tokens: rank r sent (r + 1) routes to slot r.
        physical = torch.zeros(NUM_LAYERS, 12, dtype=torch.int64)
        physical[:, rank] = rank + 1
        logical = torch.zeros(NUM_LAYERS, 8, dtype=torch.int64)
        logical.scatter_add_(1, _OLD.long(), physical)
        updater.note_snapshot(
            _snapshot(physical.tolist(), logical.tolist()), model="target"
        )
        moves = _moves(_OLD, _NEW, placement)
        for layers in ((0,), (1,)):
            updater.apply(layers, _NEW[list(layers)], moves)
            updater.log_chunk(
                layers,
                _NEW[list(layers)],
                moves,
                model="target",
                started="2026-12-24T03:00:00.000000+00:00",
                host_ms=1.0,
                device_ms=0.5,
            )
        log.removeHandler(handler)
        torch.save(records, f"{out}/{rank}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_four_gloo_ranks_log_each_chunks_cost_and_the_groups_balance(tmp_path):
    """Under all-to-all EP the snapshot's load is summed over the EP group's
    gloo group before the balance line: rank 0 logs the group's balance, every
    rank its own slots and bytes per chunk."""
    mp.spawn(
        _cost_worker,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)),
        nprocs=4,
        join=True,
    )
    from tokenspeed.runtime.moe.expert_location_updater import (
        busiest_over_mean,
        expected_rank_load,
    )

    # The group's load: slot r holds r + 1 routes, every layer.
    physical = torch.zeros(NUM_LAYERS, 12, dtype=torch.int64)
    physical[:, :4] = torch.arange(1, 5)
    logical = torch.zeros(NUM_LAYERS, 8, dtype=torch.int64)
    logical.scatter_add_(1, _OLD.long(), physical)
    for rank in range(4):
        lines = torch.load(tmp_path / f"{rank}.pt")
        assert lines[0].startswith(
            f"Expert rebalance 1 target snapshot: EP rank {rank} counted {2 * (rank + 1)} "
            "routes; load summed over 4 EP ranks in "
        )
        placement = _placement(_OLD, rank, _NODES)
        moves = _moves(_OLD, _NEW, placement)
        cost = [line for line in lines if " chunk " in line and " balance" not in line]
        assert len(cost) == 2
        for chunk, layer in enumerate((0, 1), start=1):
            m = moves[layer]
            assert cost[chunk - 1].startswith(
                f"Expert rebalance 1 target chunk {chunk} layers {layer}: EP rank {rank} "
                f"received {len(m.recv)} slots, sent {len(m.send)}, same-GPU "
                f"{len(m.local_copy)}, free-riders {len(m.free_rider)}; wrote "
            )
            assert "apply 1.000 ms host, 0.500 ms device" in cost[chunk - 1]
        balance = [line for line in lines if " balance" in line]
        if rank != 0:
            assert balance == []
            continue
        for chunk, layer in enumerate((0, 1), start=1):
            observed = busiest_over_mean(physical[layer].view(1, 4, 3).sum(-1))
            expected = busiest_over_mean(
                expected_rank_load(
                    logical[layer : layer + 1], _NEW[layer : layer + 1], 4
                )
            )
            assert balance[chunk - 1] == (
                f"Expert rebalance 1 target chunk {chunk} balance, busiest/mean per "
                f"layer {layer}: observed total {observed[0]:.4f}; expected total "
                f"{expected[0]:.4f}"
            )


# ----------------------------------------------------------------------
# Steady stride (TOKENSPEED_EPLB_STEADY_STRIDE): declined rebalances.
# ----------------------------------------------------------------------


def test_steady_stride_plans_the_first_rebalances_then_every_nth():
    from tokenspeed.runtime.moe.expert_location_updater import (
        STEADY_AFTER_REBALANCES,
        steady_stride_declines,
    )

    after = STEADY_AFTER_REBALANCES
    assert after == 12
    for stride in (0, 1):
        assert not any(steady_stride_declines(k, stride) for k in range(1, 100))
    declined = [k for k in range(1, after + 13) if steady_stride_declines(k, 4)]
    assert declined == [13, 14, 15, 17, 18, 19, 21, 22, 23]
    assert [
        k for k in range(after + 1, after + 9) if not steady_stride_declines(k, 2)
    ] == [
        14,
        16,
        18,
        20,
    ]


def test_a_declined_rebalance_keeps_the_counters_and_its_chunks_move_nothing(
    monkeypatch, caplog
):
    import logging

    from tokenspeed.runtime.moe.expert_location_updater import STEADY_AFTER_REBALANCES

    old_map = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
    placement = _placement(old_map, 0, (0, 0))
    placement.physical_load.copy_(torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]))
    weights = _weights(placement)

    def updater():
        return ExpertLocationUpdater(
            placement,
            weights,
            process_group=mock.Mock(name="pg"),
            peer_ranks=(0, 1),
            ep_rank=0,
            all_to_all_ep=False,
            num_groups=None,
            num_nodes=1,
        )

    empty = _moves(old_map, old_map, placement)
    # Off (unset): never declines, never skips.
    monkeypatch.delenv("TOKENSPEED_EPLB_STEADY_STRIDE", raising=False)
    off = updater()
    off.rebalance_index = 40
    assert off.steady_stride == 0 and not off.declines_next_snapshot()
    assert not off.skips_chunk((0, 1), old_map, empty)
    monkeypatch.setenv("TOKENSPEED_EPLB_STEADY_STRIDE", "4")
    up = updater()
    assert up.steady_stride == 4
    up.rebalance_index = STEADY_AFTER_REBALANCES - 1
    assert not up.declines_next_snapshot()  # the 12th is planned
    up.rebalance_index = STEADY_AFTER_REBALANCES
    assert up.declines_next_snapshot()
    snapshot = placement.empty_load_snapshot()
    with caplog.at_level(
        logging.INFO, logger="tokenspeed.runtime.moe.expert_location_updater"
    ):
        up.note_declined(model="target")
    assert up.rebalance_index == 13
    assert (
        caplog.records[-1]
        .getMessage()
        .startswith(
            "Expert rebalance 13 target declined (steady stride 4 after 12): counters kept, "
            "no move; at "
        )
    )
    # The empty snapshot: the live rows, no routes; the counters are untouched.
    assert torch.equal(snapshot.physical_to_logical_map, old_map.to(torch.int32)) or (
        snapshot.physical_to_logical_map.tolist() == old_map.tolist()
    )
    assert not snapshot.physical_count.any() and not snapshot.logical_count.any()
    assert tuple(snapshot.logical_count.shape) == (2, 4)
    assert placement.physical_load.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    # Its chunks: no P2P, no copy, no switch.
    with (
        mock.patch.object(dist, "batch_isend_irecv", side_effect=AssertionError("P2P")),
        mock.patch.object(
            placement, "switch_layer", side_effect=AssertionError("switch")
        ),
    ):
        assert up.skips_chunk((0,), old_map[:1], {0: empty[0]})
        assert up.skips_chunk((1,), old_map[1:], {1: empty[1]})
    # A move or a changed row inside a declined rebalance is refused.
    moved = _moves(old_map, torch.tensor([[1, 0, 2, 3], [3, 2, 1, 0]]), placement)
    with pytest.raises(RuntimeError, match="declined rebalance"):
        up.skips_chunk((0,), torch.tensor([[1, 0, 2, 3]]), {0: moved[0]})
    with pytest.raises(RuntimeError, match="declined rebalance"):
        up.skips_chunk((1,), torch.tensor([[3, 2, 0, 1]]), {1: empty[1]})
    # A planned rebalance ends the declined state: its chunks run as before.
    up.rebalance_index = STEADY_AFTER_REBALANCES + 3
    assert not up.declines_next_snapshot()  # the 16th
    up.note_snapshot(placement.snapshot_load(), model="target")
    assert up.rebalance_index == 16 and not up.skips_chunk(
        (0,), old_map[:1], {0: empty[0]}
    )
    assert not placement.physical_load.any()


def test_the_empty_snapshot_splits_no_routes_by_step_kind_when_the_counters_do():
    from tokenspeed.runtime.moe.expert_load_rows import EXPERT_LOAD_STEP_KINDS

    old_map = torch.tensor([[0, 1, 2, 0]])
    placement = ExpertLocationMetadata.from_physical_to_logical_map(
        old_map, 3, ep_size=2, ep_rank=0, ep_rank_nodes=(0, 0)
    )
    placement.enable_load_recording(
        Mapping(rank=0, world_size=2, moe_ep_size=2),
        local_rows=False,
        windowed=False,
        by_step_kind=True,
    )
    snapshot = placement.empty_load_snapshot()
    kinds = len(EXPERT_LOAD_STEP_KINDS)
    assert tuple(snapshot.physical_count_by_step_kind.shape) == (kinds, 1, 4)
    assert tuple(snapshot.logical_count_by_step_kind.shape) == (kinds, 1, 3)
    assert not snapshot.logical_count_by_step_kind.any()
    assert (
        snapshot.logical_count_by_step_kind.sum(0).tolist()
        == snapshot.logical_count.tolist()
    )
