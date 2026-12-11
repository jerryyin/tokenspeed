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


@pytest.mark.parametrize("enable_eplb", [False, True])
def test_serving_splits_the_recorder_by_step_kind_without_online_eplb(enable_eplb):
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
    # The online rebalance snapshots the counters itself and balances their sum.
    assert (placement.load_by_step_kind is None) == enable_eplb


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

    placement = _placement()
    executor = SimpleNamespace(model_runner=SimpleNamespace(expert_placement=placement))
    ctx = SimpleNamespace(
        forward_mode=mode,
        global_num_tokens=global_num_tokens,
        all_decode_or_idle=all_decode_or_idle,
    )
    ModelExecutor._begin_expert_load_step(executor, ctx)
    assert placement._load_step_kind == kind
    assert placement.forwards_by_step_kind[kind] == 1
    # Without a placement, or without the split, nothing happens.
    for runner in (
        SimpleNamespace(expert_placement=None),
        SimpleNamespace(expert_placement=_placement(by_step_kind=False)),
    ):
        ModelExecutor._begin_expert_load_step(SimpleNamespace(model_runner=runner), ctx)
