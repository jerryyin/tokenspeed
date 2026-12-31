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


"""Request identity and stop accounting on the CPU execution path."""

import os
import re
import sys

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from test.runtime.test_device_events import records, stream
from test.runtime.test_qsa_verify_lifecycle import _run, _runner
from test.runtime.test_rust_host import (
    _CpuExecutor,
    _data_plane,
    _launch_data_parallel_forward,
)

from tokenspeed.runtime.engine import rust_host
from tokenspeed.runtime.execution import device_events as device
from tokenspeed.runtime.execution import model_executor
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.device import DeviceHandle
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_events import ForwardEvents
from tokenspeed.runtime.execution.forward_step import CapturedDecodeGraph
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.types import StopCriteria
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo


@pytest.fixture
def capacity(stream, monkeypatch):
    for module in (device, model_executor, rust_host):
        monkeypatch.setattr(module, "CAPACITY_EVENTS", True)
    return stream


def test_capacity_switch_at_import():
    enabled = bool(
        os.environ.get("TOKENSPEED_REQUEST_EVENTS_DIR")
        and re.fullmatch("[0-9a-f]{40}", os.environ.get("TOKENSPEED_DEVICE_EVENTS", ""))
        and os.environ.get("TOKENSPEED_CAPACITY_EVENTS") == "1"
    )
    assert device.CAPACITY_EVENTS == enabled
    if not enabled:
        return
    executor, _, _ = _sample(True)
    assert executor.acceptance_buffer.values.tolist() == [3, 3, 4, 1]


def _sample(enabled):
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.full_vocab_topk = executor.drafter = executor.tree_spec = None
    executor._simulated_accept_length = None
    executor.sampling_backend = GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=3.51,
            random_seed=42,
            sampling_stream="batch",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=4,
            max_draft_tokens_per_req=6,
            max_req_pool_size=4,
            vocab_size=32,
            device="cpu",
        )
    )
    executor.runtime_states = RuntimeStates(4, 32, 32, 6, "cpu")
    executor.request_ends = torch.zeros(4, dtype=torch.int32)
    if enabled:
        executor.acceptance_buffer = device.AcceptanceBuffer(executor.request_ends)
    ib = executor.input_buffers = InputBuffers(4, 24, 4, device="cpu")
    slots = ib.state_write_req_pool_indices_buf
    slots.copy_(torch.arange(4))
    ib.force_single_token_verify_buf[3] = True
    states = executor.runtime_states
    states.valid_cache_lengths.fill_(10)
    states.bind_stop_criteria(
        [10, 11, 12, 13],
        [0, 1, 2, 3],
        [
            StopCriteria((), 13),
            StopCriteria((2,), 30),
            StopCriteria((), 30),
            StopCriteria((), 30),
        ],
    )
    states.stopped[2] = True
    backend = executor.sampling_backend
    backend._prepare_synthetic_acceptance()
    candidates = torch.arange(6, dtype=torch.int32).repeat(4, 1)
    info = SamplingBatchInfo(
        device="cpu",
        req_pool_indices=slots,
        point_proposal_ids=torch.zeros(5, 5, dtype=torch.int32),
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=4,
        num_extends=0,
        input_num_tokens=24,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 4, 6),
    )
    output = LogitsProcessorOutput(
        None, next_token_ids=torch.full((24,), 9, dtype=torch.int32)
    )
    tokens, post = executor._run_sampling(output, info, ctx, candidates)
    return executor, tokens, post


def test_real_sampler_preserves_rng_tokens_and_stop_state(monkeypatch):
    monkeypatch.setattr(model_executor, "CAPACITY_EVENTS", False)
    original, tokens, lengths = _sample(False)
    monkeypatch.setattr(model_executor, "CAPACITY_EVENTS", True)
    observed, actual, post = _sample(True)
    assert lengths.tolist() == post.tolist() == [2, 2, 0, 1]
    assert (
        observed.request_ends.tolist() == original.request_ends.tolist() == [1, 1, 1, 0]
    )
    assert torch.equal(observed.runtime_states.stopped, original.runtime_states.stopped)
    assert torch.equal(tokens, actual)
    assert torch.equal(
        original.sampling_backend._synthetic_generator.get_state(),
        observed.sampling_backend._synthetic_generator.get_state(),
    )
    assert observed.acceptance_buffer.values.tolist() == [3, 3, 4, 1]


def test_replays_survive_terminal_overlap_and_reuse(capacity, tmp_path):
    runner, _, _ = _runner(
        use_graph=True, has_drafter=False, consumers=(), fail_forward=False
    )
    events = ForwardEvents.configured(0, 1, role="null", dp_rank=0)
    ended = torch.zeros(4, dtype=torch.int32)
    values = device.AcceptanceBuffer(ended)
    lengths = torch.zeros_like(ended)
    draws = iter(([4, 3], [3, 4], [4, 4]))

    # Trace the copy once. Replaying the tensor operations must work without
    # running the Python snapshot method again.
    captured_copy = make_fx(lambda raw: values.snapshot(raw))(lengths)

    class Replay:
        def replay(self):
            lengths[:2] = torch.tensor(next(draws))
            lengths[2:] = 99
            captured_copy(lengths)
            lengths[0] = next(kept)
            ended[0] = int(lengths[0] < 4)
            capacity.now += 1

    kept = iter((1, 0, 4))
    graph = Replay()
    with device.capture_operations(graph):
        with device.device_range("sampling"):
            pass
    outputs = torch.arange(16), lengths, None, None, None
    runner.graphs = {
        ("default", 4): CapturedDecodeGraph(graph, outputs, state_commit=None)
    }
    for ids in ((7, 8), (7, 8), (9, 8)):
        with events.launch(False, ids, ([8], [2], [0], [])) as event:
            values.begin(2)
            _, post, *_ = _run(runner, ForwardMode.DECODE)
            with device.device_range("output_d2h"):
                values.stage(
                    ids,
                    ForwardOutputLayout(0, 0, 2, 4),
                    post.clone(),
                    ended[:2].clone(),
                )
        events.write(event)
    assert len(events.device.pending) == 3
    capacity.completed = capacity.now
    events.close()
    data = records(tmp_path)
    assert data[0]["capacity"] and data[0]["role"] == "null" and data[0]["dp_rank"] == 0
    assert data[-1]["dropped"] == 0
    assert [r["admissions"] for r in data if r["event"] == "submit"] == [
        [7, 8],
        [7, 8],
        [9, 8],
    ]
    results = [r for r in data if r["event"] == "result"]
    assert [r["index"] for r in results] == [1, 2, 3]
    assert [
        (a["pre_stop"], a["post_stop"], a["ended"])
        for a in (r["acceptance"] for r in results)
    ] == [([4, 3], [1, 3], [1, 0]), ([3, 4], [0, 4], [1, 0]), ([4, 4], [4, 4], [0, 0])]


@pytest.mark.parametrize(
    "case,error",
    [
        ("pending", "pending_at_close"),
        ("duplicate", "admission_keys"),
        ("zero", "admission_keys"),
        ("rank", "rank_keys"),
        ("clock", "execute_clock"),
        ("permuted", "width_keys"),
        ("stale", "invalid_widths"),
        ("unmarked", "missing_copy_marker"),
        ("missing", "missing_widths"),
        ("short", "invalid_widths"),
        ("uncut", "invalid_widths"),
        ("extends", "extend_keys"),
    ],
)
def test_incomplete_launch_never_reports_widths(capacity, tmp_path, case, error):
    events = ForwardEvents.configured(0, role="null", dp_rank=int(case == "rank"))
    ids = {"duplicate": (4, 4), "zero": (0, 4)}.get(case, (3, 4))
    pre = torch.tensor([3, 4], dtype=torch.int32)
    buf = device.AcceptanceBuffer(pre)
    buf.snapshot(pre)
    with events.launch(
        False,
        ids,
        ([12], [2], [int(case == "extends")], []),
        execute_ns=-1 if case == "clock" else None,
    ) as event:
        buf.begin(2)
        if case != "stale":
            buf.snapshot(pre)
        with device.device_range("execution" if case == "unmarked" else "output_d2h"):
            if case != "missing":
                post = (
                    pre[:1]
                    if case == "short"
                    else torch.tensor([1, 4], dtype=torch.int32)
                )
                ended = torch.tensor([int(case != "uncut"), 0], dtype=torch.int32)
                buf.stage(
                    ids[::-1] if case == "permuted" else ids,
                    ForwardOutputLayout(0, 0, 2, 6),
                    post,
                    ended,
                )
    events.write(event)
    if case != "pending":
        capacity.completed = capacity.now
    events.close()
    _, _, result, close = records(tmp_path)
    assert result["error"] == error and "acceptance" not in result
    assert close["dropped"] == 1


def test_forward_queue_follows_admission_even_when_wire_id_repeats(capacity, tmp_path):
    events = ForwardEvents.configured(0, 2, role="null", dp_rank=0)
    executor = _CpuExecutor(output_token_cumulative_probs=None)
    plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False),
        forward_events=events,
    )
    for admission in (42, 73):
        pending = _launch_data_parallel_forward(plane, admission_id=admission)
        plane.release(["r1"])
        assert plane.complete(pending)[:2] == ([100], [1])
        assert pending.results.copy_event.waits == 1
        plane.note_committed(pending)
    events.close()
    rows = records(tmp_path)
    assert [
        (r["event"], r["after_index"], r["admissions"])
        for r in rows
        if "after_index" in r
    ] == [
        ("forward_admit", 0, [42]),
        ("forward_release", 1, [42]),
        ("forward_admit", 1, [73]),
        ("forward_release", 2, [73]),
    ]
    for i, submit in enumerate((r for r in rows if r["event"] == "submit"), 1):
        assert submit["index"] == i and submit["execute_ns"] <= submit["before"][0]
        assert submit["admissions"] == [[42], [73]][i - 1]
    # The stand-in executor did no device work.
    assert rows[-1]["dropped"] == 2
    assert "r1" not in str(rows) and "output_tokens" not in str(rows)


def test_compact_prompt_mixed_with_decode_and_idle_startup(capacity, tmp_path):
    events = ForwardEvents.configured(0, 2, role="null", dp_rank=0)
    with events.launch(True, (), ([0, 6], [0, 1], [0, 0], [])):
        with device.device_range("execution", idle=True):
            pass
    ids = (1, 3, 5)
    with events.launch(False, ids, ([11, 6], [3, 1], [2, 0], [])) as event:
        widths = torch.tensor([1, 0, 4], dtype=torch.int32)
        buffer = device.AcceptanceBuffer(widths)
        buffer.begin(3)
        buffer.snapshot(widths)
        with device.device_range("output_d2h"):
            buffer.stage(
                ids, ForwardOutputLayout(2, 1, 1, 6), widths, torch.zeros_like(widths)
            )
    events.write(event)
    capacity.completed = capacity.now
    events.close()
    _, idle, mixed, startup, result, close = records(tmp_path)
    assert idle["phase"] == "startup" and idle["admissions"] == []
    assert "acceptance" not in startup and startup["error"] is None
    assert mixed["admissions"] == list(ids) and close["dropped"] == 0
    assert result["acceptance"] == dict(
        pre_stop=[1, 0, 4],
        post_stop=[1, 0, 4],
        ended=[0, 0, 0],
        extends=2,
        prefill_outputs=1,
        decode_width=6,
    )
