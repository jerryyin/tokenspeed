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

"""Expert load counted apart for decode-only and prefill-carrying steps.

Device-free: the step kind of a forward, the counters' split through the
router's own counting path (padded rows excluded), the per-rank record, the
merge of the ranks' records, and where serving turns the split on.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.moe import expert_location
from tokenspeed.runtime.moe.expert_load_rows import (
    EXPERT_LOAD_STEP_KINDS,
    LayerExpertLoad,
    expert_load_step_kind,
)
from tokenspeed.runtime.moe.expert_location import (
    ExpertLocationMetadata,
    build_expert_placement,
    merge_expert_load_records,
)

DECODE, PREFILL = range(2)


@pytest.mark.parametrize(
    "is_decode_or_idle,dp_gathered,all_decode_or_idle,kind",
    [
        # Without attention-DP metadata the rank's own forward decides.
        (True, False, False, DECODE),
        (False, False, False, PREFILL),
        # Under attention DP the step decides: a decode rank in a step another
        # rank fills with prefill counts as prefill-carrying.
        (True, True, True, DECODE),
        (True, True, False, PREFILL),
        (False, True, False, PREFILL),
    ],
)
def test_step_kind_is_the_steps_not_the_ranks(
    is_decode_or_idle, dp_gathered, all_decode_or_idle, kind
):
    assert EXPERT_LOAD_STEP_KINDS == ("decode", "prefill")
    assert (
        expert_load_step_kind(
            is_decode_or_idle=is_decode_or_idle,
            dp_gathered=dp_gathered,
            all_decode_or_idle=all_decode_or_idle,
        )
        == kind
    )


def _placement(ep_rank: int = 0, *, by_step_kind: bool = True):
    # One layer, four logical experts permuted over two ranks: slot p holds
    # logical expert [2, 3, 0, 1][p].
    placement = ExpertLocationMetadata.from_physical_to_logical_map(
        torch.tensor([[2, 3, 0, 1]]),
        4,
        ep_size=2,
        ep_rank=ep_rank,
        ep_rank_nodes=(0, 0),
    )
    placement.enable_load_recording(
        Mapping(rank=ep_rank, world_size=2, moe_ep_size=2),
        local_rows=True,
        windowed=False,
        by_step_kind=by_step_kind,
    )
    placement.reserve_load_rows(8)
    return placement


def _route(placement, slots, *, live=None):
    """One forward's routing count, as the router does it (``[rows, 2]`` slots)."""
    ids = torch.tensor(slots, dtype=torch.int32)
    load = LayerExpertLoad(placement.physical_load[0], placement.load_rows)
    if live is None:
        load.record(ids)
    else:
        with placement.load_rows.local_replay(ids.shape[0], live):
            load.record(ids)


def test_counts_are_kept_apart_by_step_kind_and_padding_is_not_counted():
    placement = _placement()
    placement.begin_load_step(DECODE)
    _route(placement, [[0, 1], [0, 2]])
    placement.begin_load_step(DECODE)
    # A padded decode replay: only its first row is live.
    _route(placement, [[1, 3], [0, 0], [0, 0]], live=1)
    placement.begin_load_step(PREFILL)
    _route(placement, [[2, 3], [2, 3], [3, 1]])
    placement.begin_load_step(DECODE)
    _route(placement, [[0, 3]])
    # The last kind's counts are still in the live counters when dumped.
    record = placement.load_record(placement.physical_load.clone())
    decode = [3, 2, 1, 2]
    prefill = [0, 1, 2, 3]
    assert record["step_kinds"] == ["decode", "prefill"]
    assert record["physical_count_by_step_kind"].tolist() == [[decode], [prefill]]
    # Logical expert of slot p is [2, 3, 0, 1][p].
    assert record["logical_count_by_step_kind"].tolist() == [
        [[decode[2], decode[3], decode[0], decode[1]]],
        [[prefill[2], prefill[3], prefill[0], prefill[1]]],
    ]
    assert record["physical_count"].tolist() == [[3, 3, 3, 5]]
    assert record["logical_count"].tolist() == [[3, 5, 3, 3]]
    assert record["forwards_by_step_kind"].tolist() == [3, 1]
    placement.reset_load()
    assert not placement.load_by_step_kind.any()
    assert not placement.physical_load.any()
    assert placement.forwards_by_step_kind == [0, 0]
    record = placement.load_record(placement.physical_load)
    assert not record["physical_count_by_step_kind"].any()


def test_without_the_split_the_record_keeps_its_format():
    placement = _placement(by_step_kind=False)
    placement.begin_load_step(PREFILL)  # a no-op without the split
    _route(placement, [[0, 1]])
    record = placement.load_record(placement.physical_load)
    assert placement.load_by_step_kind is None
    assert set(record) == {
        "physical_count",
        "logical_count",
        "physical_to_logical_map",
        "ep_rank",
        "ep_size",
    }
    assert record["physical_count"].tolist() == [[1, 1, 0, 0]]


def test_records_merge_by_step_kind_across_ranks(tmp_path):
    paths = []
    for ep_rank in (0, 1):
        placement = _placement(ep_rank)
        placement.begin_load_step(DECODE)
        _route(placement, [[0, 1]] * (ep_rank + 1))
        placement.begin_load_step(PREFILL)
        _route(placement, [[2, 3]] * (ep_rank + 1))
        path = tmp_path / f"p-TP{ep_rank}.expert-load.pt"
        torch.save(placement.load_record(placement.physical_load), path)
        paths.append(path)
    merged = merge_expert_load_records(paths)
    assert merged["step_kinds"] == ["decode", "prefill"]
    assert merged["physical_count_by_step_kind"].tolist() == [
        [[3, 3, 0, 0]],
        [[0, 0, 3, 3]],
    ]
    assert merged["logical_count_by_step_kind"].tolist() == [
        [[0, 0, 3, 3]],
        [[3, 3, 0, 0]],
    ]
    assert merged["forwards_by_step_kind"].tolist() == [2, 2]
    assert merged["logical_count"].tolist() == [[3, 3, 3, 3]]
    # A record without the split merges by total load only.
    legacy = _placement(by_step_kind=False)
    _route(legacy, [[0, 1]])
    torch.save(legacy.load_record(legacy.physical_load), tmp_path / "x.expert-load.pt")
    merged = merge_expert_load_records(paths + [tmp_path / "x.expert-load.pt"])
    assert "logical_count_by_step_kind" not in merged
    assert merged["logical_count"].tolist() == [[3, 3, 4, 4]]


@pytest.mark.parametrize(
    "enable_eplb,eplb_algorithm,split",
    [
        (False, "auto", True),
        # The online rebalance balances the counters' sum...
        (True, "auto", False),
        (True, "deepseek", False),
        # ...unless its planner balances the step kinds as objectives.
        (True, "vector_lpt", True),
    ],
)
def test_serving_splits_the_recorder_by_step_kind_without_online_eplb(
    enable_eplb, eplb_algorithm, split
):
    from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM

    class Placed(BaseCausalLM):
        supports_expert_placement = True

    args = SimpleNamespace(
        ep_num_redundant_experts=0,
        init_expert_location="trivial",
        expert_distribution_recorder_mode="stat",
        ep_dispatch_algorithm="static",
        all2all_backend="none",
        enable_eplb=enable_eplb,
        eplb_algorithm=eplb_algorithm,
        eplb_window_size=None,
        eplb_rebalance_num_iterations=10,
        mapping=Mapping(rank=0, world_size=2, moe_ep_size=2),
    )
    with (
        mock.patch.object(
            expert_location, "get_model_architecture", return_value=(Placed, "Placed")
        ),
        mock.patch.object(
            expert_location,
            "compute_initial_expert_location_metadata",
            return_value=ExpertLocationMetadata.from_physical_to_logical_map(
                torch.arange(4).repeat(1, 1),
                4,
                ep_size=2,
                ep_rank=0,
                ep_rank_nodes=(0, 0),
            ),
        ),
        mock.patch.object(
            expert_location.ModelConfigForExpertLocation,
            "from_model_config",
            return_value=expert_location.ModelConfigForExpertLocation(
                num_layers=1, num_logical_experts=4
            ),
        ),
    ):
        placement = build_expert_placement(
            args, SimpleNamespace(hf_config=None), draft=False
        )
    assert placement.physical_load is not None
    assert (placement.load_by_step_kind is not None) == split


@pytest.mark.parametrize(
    "mode,global_num_tokens,all_decode_or_idle,kind",
    [
        (ForwardMode.DECODE, None, False, DECODE),
        (ForwardMode.MIXED, None, False, PREFILL),
        (ForwardMode.EXTEND, None, False, PREFILL),
        (ForwardMode.DECODE, [4, 7], True, DECODE),
        (ForwardMode.DECODE, [4, 7], False, PREFILL),
    ],
)
def test_the_executor_names_each_served_forwards_step_kind(
    mode, global_num_tokens, all_decode_or_idle, kind
):
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    placement, draft = _placement(), _placement()
    executor = SimpleNamespace(
        model_runner=SimpleNamespace(expert_placement=placement),
        _draft_model_runner=SimpleNamespace(expert_placement=draft),
    )
    ctx = SimpleNamespace(
        forward_mode=mode,
        global_num_tokens=global_num_tokens,
        all_decode_or_idle=all_decode_or_idle,
    )
    ModelExecutor._begin_expert_load_step(executor, ctx)
    # The draft's counters, recorded apart, take the step's kind too.
    for counted in (placement, draft):
        assert counted._load_step_kind == kind
        assert counted.forwards_by_step_kind[kind] == 1
    # Without a placement, or without the split, nothing happens.
    for runner in (
        SimpleNamespace(expert_placement=None),
        SimpleNamespace(expert_placement=_placement(by_step_kind=False)),
    ):
        ModelExecutor._begin_expert_load_step(
            SimpleNamespace(model_runner=runner, _draft_model_runner=None), ctx
        )


@pytest.mark.parametrize(
    "enable_eplb,recorder,redundant,supports_draft,built",
    [
        # The recorder counts a supporting draft apart, in a trivial placement.
        (False, "stat", 0, True, True),
        (False, "stat", 0, False, False),
        # Target replicas would give the draft replicated slots: no draft count.
        (False, "stat", 8, True, False),
        (False, None, 0, True, False),
        # Online EPLB keeps its own rule (--eplb-balance-draft).
        (True, "stat", 0, True, True),
    ],
)
def test_the_recorder_counts_a_supporting_draft_apart(
    enable_eplb, recorder, redundant, supports_draft, built
):
    from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM

    class Draft(BaseCausalLM):
        supports_expert_placement = True
        supports_draft_eplb = supports_draft

    args = SimpleNamespace(
        ep_num_redundant_experts=redundant,
        init_expert_location="trivial",
        expert_distribution_recorder_mode=recorder,
        ep_dispatch_algorithm="static",
        all2all_backend="none",
        enable_eplb=enable_eplb,
        eplb_algorithm="auto",
        eplb_balance_draft=True if enable_eplb else None,
        eplb_window_size=None,
        eplb_rebalance_num_iterations=10,
        mapping=Mapping(rank=0, world_size=2, moe_ep_size=2),
    )
    with (
        mock.patch.object(
            expert_location, "get_model_architecture", return_value=(Draft, "Draft")
        ),
        mock.patch.object(
            expert_location.ModelConfigForExpertLocation,
            "from_model_config",
            return_value=expert_location.ModelConfigForExpertLocation(
                num_layers=1, num_logical_experts=4
            ),
        ),
        mock.patch.object(
            ExpertLocationMetadata,
            "init_trivial",
            return_value=ExpertLocationMetadata.from_physical_to_logical_map(
                torch.arange(4).repeat(1, 1),
                4,
                ep_size=2,
                ep_rank=0,
                ep_rank_nodes=(0, 0),
            ),
        ),
    ):
        placement = build_expert_placement(
            args, SimpleNamespace(hf_config=None), draft=True
        )
    assert (placement is not None) == built
    if built:
        assert placement.physical_to_logical_map.tolist() == [[0, 1, 2, 3]]
        assert placement.physical_load is not None
        assert (placement.load_by_step_kind is not None) == (not enable_eplb)


def test_the_dump_writes_the_drafts_record_beside_the_targets(tmp_path):
    import contextlib

    from tokenspeed.runtime.execution.device import DeviceHandle

    target, draft = _placement(), _placement()
    for placement, slots in ((target, [[0, 1]]), (draft, [[2, 3], [2, 3]])):
        placement.begin_load_step(PREFILL)
        _route(placement, slots)

    class _DeviceModule:
        @staticmethod
        def stream(stream):
            return contextlib.nullcontext()

    handle = DeviceHandle(
        SimpleNamespace(
            device="cpu",
            device_module=_DeviceModule(),
            execution_stream="execution-stream",
            complete_pending_drafting=lambda: None,
            draft_model_runner=SimpleNamespace(expert_placement=draft),
        ),
        fence_l2_transfers_before_forward=False,
    )
    expert_location.set_global_expert_location_metadata(target)
    try:
        path = tmp_path / f"p-TP0{expert_location.EXPERT_LOAD_RECORD_SUFFIX}"
        record = handle.dump_expert_load(str(path))
        saved = torch.load(
            tmp_path / f"p-TP0{expert_location.DRAFT_EXPERT_LOAD_RECORD_SUFFIX}",
            weights_only=True,
        )
        handle.reset_expert_load()
    finally:
        expert_location.set_global_expert_location_metadata(None)
    assert record["physical_count_by_step_kind"].tolist() == [
        [[0, 0, 0, 0]],
        [[1, 1, 0, 0]],
    ]
    assert saved["physical_count_by_step_kind"].tolist() == [
        [[0, 0, 0, 0]],
        [[0, 0, 2, 2]],
    ]
    # The directory scan --init-expert-location runs finds the target's record only.
    assert sorted(p.name for p in tmp_path.glob("*.expert-load.pt")) == [path.name]
    assert not draft.load_by_step_kind.any() and not draft.physical_load.any()
    assert not target.load_by_step_kind.any() and not target.physical_load.any()


def _live(slots_by_layer, ep_size=2):
    """A live-rebalanced placement split by step kind: ``slots_by_layer`` its
    ``[layers, physical]`` logical ids."""
    rows = torch.tensor(slots_by_layer)
    placement = ExpertLocationMetadata.from_physical_to_logical_map(
        rows,
        int(rows.max()) + 1,
        ep_size=ep_size,
        ep_rank=0,
        ep_rank_nodes=(0,) * ep_size,
    )
    placement.enable_load_recording(
        Mapping(rank=0, world_size=ep_size, moe_ep_size=ep_size),
        local_rows=True,
        windowed=False,
        by_step_kind=True,
    )
    placement.reserve_load_rows(8)
    return placement


def _count(placement, layer, slots):
    """One forward's routes of ``layer`` (``[rows, 2]`` slots), as the router counts."""
    LayerExpertLoad(placement.physical_load[layer], placement.load_rows).record(
        torch.tensor(slots, dtype=torch.int32)
    )


def test_a_live_snapshot_keeps_each_step_kind_credited_under_the_map_at_dispatch():
    """Under --enable-eplb with vector_lpt the snapshot carries each step
    kind's load, every route credited to the logical expert its slot held when
    it was dispatched, across table switches between and within the kinds."""
    placement = _live([[0, 1, 2, 3], [0, 1, 2, 3]])
    placement.begin_load_step(DECODE)
    _count(placement, 0, [[0, 1], [0, 2]])  # decode: logical 0, 1, 0, 2
    _count(placement, 1, [[3, 3]])  # decode: logical 3, 3
    # A chunk switches layer 0 while decode counts sit in the live counters:
    # slots 0 and 3 trade experts.
    placement.update_layers([0], torch.tensor([[3, 1, 2, 0]]))
    _count(placement, 0, [[0, 3]])  # decode: logical 3, 0
    placement.begin_load_step(PREFILL)  # the decode counts leave for their row
    _count(placement, 0, [[0, 0], [1, 2]])  # prefill: logical 3, 3, 1, 2
    # A second switch of layer 0, now with decode counts in their kind's row
    # and prefill counts live: back to the identity.
    placement.update_layers([0], torch.tensor([[0, 1, 2, 3]]))
    _count(placement, 0, [[3, 3]])  # prefill: logical 3, 3
    placement.begin_load_step(DECODE)
    _count(placement, 1, [[0, 1]])  # decode: logical 0, 1
    snapshot = placement.snapshot_load()
    decode = [[3, 1, 1, 1], [1, 1, 0, 2]]
    prefill = [[0, 1, 1, 4], [0, 0, 0, 0]]
    assert snapshot.logical_count_by_step_kind.tolist() == [decode, prefill]
    assert torch.equal(
        snapshot.logical_count, snapshot.logical_count_by_step_kind.sum(0)
    )
    assert torch.equal(
        snapshot.physical_count, snapshot.physical_count_by_step_kind.sum(0)
    )
    # Per slot, where the routes went, whatever the slot held.
    assert snapshot.physical_count_by_step_kind.tolist() == [
        [[3, 1, 1, 1], [1, 1, 0, 2]],
        [[2, 1, 1, 2], [0, 0, 0, 0]],
    ]
    assert int(snapshot.physical_count.sum()) == int(snapshot.logical_count.sum())
    # The snapshot started a new window.
    assert not placement.physical_load.any() and not placement.load_by_step_kind.any()
    assert not placement._logical_correction_by_step_kind.any()
    empty = placement.snapshot_load()
    assert not empty.logical_count_by_step_kind.any()


def test_a_live_snapshot_without_the_split_keeps_its_fields():
    placement = _live([[0, 1, 2, 3]])
    placement.load_by_step_kind = None
    _count(placement, 0, [[0, 1]])
    snapshot = placement.snapshot_load()
    assert snapshot.logical_count_by_step_kind is None
    assert snapshot.physical_count_by_step_kind is None
    assert snapshot.logical_count.tolist() == [[1, 1, 0, 0]]


@pytest.mark.parametrize("draft", [False, True])
def test_the_host_hands_the_controller_the_split_as_a_fourth_item(draft):
    """rust_host.HostDataPlane.snapshot_expert_load: three lists as main's
    controller reads them, and the logical load per step kind as a fourth only
    when the counters split it (the draft's layers after the target's)."""
    from tokenspeed.runtime.engine import rust_host
    from tokenspeed.runtime.moe.expert_location import ExpertLoadSnapshot

    def snap(layers, experts, by_kind):
        physical = torch.arange(layers * experts).view(layers, experts)
        split = torch.stack([physical, 2 * physical]) if by_kind else None
        return ExpertLoadSnapshot(
            physical_count=physical if split is None else split.sum(0),
            physical_to_logical_map=torch.arange(experts).repeat(layers, 1),
            logical_count=physical if split is None else split.sum(0),
            physical_count_by_step_kind=split,
            logical_count_by_step_kind=split,
        )

    for by_kind in (False, True):
        snapshots = {False: snap(2, 4, by_kind), True: snap(1, 3, by_kind)}
        plane = SimpleNamespace(
            _device=SimpleNamespace(
                snapshot_expert_load=lambda *, draft: snapshots[draft]
            ),
            _draft_layer_offset=2 if draft else None,
        )
        load = rust_host.HostDataPlane.snapshot_expert_load(plane)
        assert len(load) == (4 if by_kind else 3)
        assert len(load[0]) == len(load[2]) == (3 if draft else 2)
        if by_kind:
            expected = [
                snapshots[False].logical_count_by_step_kind[k].tolist()
                + (
                    snapshots[True].logical_count_by_step_kind[k].tolist()
                    if draft
                    else []
                )
                for k in range(2)
            ]
            assert load[3] == expected
    if draft:
        snapshots = {False: snap(2, 4, True), True: snap(1, 3, False)}
        plane = SimpleNamespace(
            _device=SimpleNamespace(
                snapshot_expert_load=lambda *, draft: snapshots[draft]
            ),
            _draft_layer_offset=2,
        )
        with pytest.raises(RuntimeError, match="both count their step kinds apart"):
            rust_host.HostDataPlane.snapshot_expert_load(plane)
