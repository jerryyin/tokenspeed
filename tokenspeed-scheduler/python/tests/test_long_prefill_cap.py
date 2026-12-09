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

"""The per-request prompt-token cap through the binding.

SchedulerConfig.long_prefill_token_threshold (vLLM's long_prefill_token_threshold)
and the batch's count of the rows it shortened, Batch.capped_prefills, which the
engine's batch log reports. The round makeup itself is tested in
tests/cpp/test_long_prefill_cap.cpp.
"""

import pytest

ts = pytest.importorskip("tokenspeed_scheduler")

BUDGET = 64


def make_config(cap: int = 0) -> "ts.SchedulerConfig":
    cfg = ts.SchedulerConfig()
    cfg.prefix_granularity = 4
    cfg.max_scheduled_tokens = BUDGET
    cfg.max_batch_size = 8
    cfg.max_resident_requests = cfg.max_batch_size
    cfg.num_device_pages = 1024
    cfg.num_snapshot_pages = 1  # never retracts
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full_attention",
            block_granularity=cfg.prefix_granularity,
            total_pages=cfg.num_device_pages,
            attn_kind=ts.AttnKind.Full,
        )
    ]
    if cap:
        cfg.long_prefill_token_threshold = cap
    return cfg


def submit(scheduler, request_id: str, count: int, start: int) -> None:
    spec = ts.RequestSpec()
    spec.request_id = request_id
    spec.tokens = list(range(start, start + count))
    scheduler.submit_requests([spec])


def test_the_cap_is_off_by_default():
    assert ts.SchedulerConfig().long_prefill_token_threshold == 0


def test_five_long_prompts_share_the_budget_under_the_cap():
    scheduler = ts.Scheduler(make_config(cap=16))
    for index, name in enumerate("abcde"):
        submit(scheduler, name, 100, 1 + 1000 * index)
    batch = scheduler.next_execution_plan().forward[0]
    assert list(batch.request_ids) == ["a", "b", "c", "d"]
    assert list(batch.input_lengths) == [16, 16, 16, 16]
    # The fourth chunk meets the budget's end too: the cap shortened three.
    assert batch.capped_prefills == 3


@pytest.mark.parametrize("cap", [0, BUDGET])
def test_without_a_binding_cap_the_round_is_as_before(cap):
    scheduler = ts.Scheduler(make_config(cap=cap))
    for index, name in enumerate("abcde"):
        submit(scheduler, name, 100, 1 + 1000 * index)
    batch = scheduler.next_execution_plan().forward[0]
    assert list(batch.request_ids) == ["a"]
    assert list(batch.input_lengths) == [BUDGET]
    assert batch.capped_prefills == 0


def test_a_lone_prompt_is_not_capped():
    scheduler = ts.Scheduler(make_config(cap=16))
    submit(scheduler, "a", 100, 1)
    batch = scheduler.next_execution_plan().forward[0]
    assert list(batch.input_lengths) == [BUDGET]
    assert batch.capped_prefills == 0


@pytest.mark.parametrize("cap", [-1, BUDGET + 1])
def test_the_scheduler_refuses_a_cap_it_cannot_run(cap):
    cfg = make_config()
    cfg.long_prefill_token_threshold = cap
    with pytest.raises(ValueError, match="long_prefill_token_threshold"):
        ts.Scheduler(cfg)
