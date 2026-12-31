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


"""Forward timing with independent CPU clocks standing in for device streams."""

import json
import os
import sys
from dataclasses import dataclass

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from test.runtime.test_qsa_verify_lifecycle import _run, _runner

from tokenspeed.runtime.execution import device_events as device
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_events import ForwardEvents, current_forward
from tokenspeed.runtime.execution.forward_step import CapturedDecodeGraph


@dataclass
class Stream:
    cuda_stream: int
    now: int = 0
    completed: int = -1


class Marker:
    def __init__(self, *, enable_timing):
        assert enable_timing
        self.stream = None

    def record(self, stream):
        assert self.stream is None
        self.stream = stream
        self.at = stream.now

    def query(self):
        return self.at <= self.stream.completed

    def elapsed_time(self, end):
        assert self.stream is end.stream and self.query() and end.query()
        return end.at - self.at


class Graph:
    pass


@pytest.fixture
def stream(monkeypatch, tmp_path):
    main = Stream(7)
    monkeypatch.setenv("TOKENSPEED_REQUEST_EVENTS_DIR", str(tmp_path))
    monkeypatch.setattr(device, "_REVISION", "b" * 40)
    monkeypatch.setattr(device, "_ENABLED", True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
    monkeypatch.setattr(torch.cuda, "Event", Marker)
    return main


def records(tmp_path):
    (path,) = (tmp_path / "device").glob("device-*.jsonl")
    data = path.read_bytes()
    assert data.endswith(b"\n")
    rows = [json.loads(line) for line in data.splitlines()]
    assert [r["seq"] for r in rows] == list(range(1, len(rows) + 1))
    assert rows[0]["event"] == "open" and rows[-1]["event"] == "close"
    return rows


@pytest.mark.parametrize(
    "capacity,sizes",
    [
        (96, [80, 76, 78, 87, 95, 83, 93, 73]),
        (120, [80, 64, 74, 119, 93, 105, 101, 62]),
        (123, [80, 64, 74, 121, 93, 105, 101, 62]),
    ],
)
def test_replay_owns_markers_until_complete(stream, tmp_path, capacity, sizes):
    runner, _, _ = _runner(
        use_graph=True, has_drafter=False, consumers=(), fail_forward=False
    )
    runner.max_tokens_per_req = runner.config.spec_num_tokens = 6
    runner.config.spec_algo = "DSPARK"
    runner.config.max_req_pool_size = capacity
    runner.input_buffers.req_pool_indices_buf = torch.arange(capacity)
    runner.input_buffers.seq_lens_buf = torch.full((capacity,), 10)
    runner._padded_bs = lambda bs, ctx: capacity
    durations = iter((5, 9))

    class Replay:
        def replay(self):
            stream.now += next(durations)

    graph = Replay()
    outputs = (torch.arange(capacity * 6), torch.ones(capacity), None, None, None)
    runner.graphs = {
        ("default", capacity): CapturedDecodeGraph(graph, outputs, state_commit=None)
    }
    with device.capture_operations(graph):
        with device.device_range("target"), device.device_range("layer", layer=2):
            pass
        with device.device_range("draft"), device.device_range("layer", layer=0):
            pass

    events = ForwardEvents.configured(0, 8)
    dp = ([6 * n for n in sizes], sizes, [0] * 8, [])
    for _ in range(2):
        with events.launch(False, tuple(range(80)), dp) as event:
            tokens, lengths, *_ = _run(runner, ForwardMode.DECODE, bs=80)
        assert torch.equal(tokens, torch.arange(480))
        assert torch.equal(lengths, torch.ones(80))
        assert runner.input_buffers.req_pool_indices_buf[80:].eq(capacity).all()
        assert event.decode == ("default", capacity)
        events.write(event)
    stream.completed = stream.now
    events.close()
    opened, template, first, second, a, b, close = records(tmp_path)
    assert opened["peers"] == 8 and opened["revision"] == "b" * 40
    assert [r["model"] for r in template["operations"] if r["name"] == "layer"] == [
        "target",
        "draft",
    ]
    assert all("duration_ms" not in r for r in template["operations"])
    assert close["dropped"] == 0 and close["dispatched"] == 2
    for i, (submit, result, duration) in enumerate(((first, a, 5), (second, b, 9)), 1):
        assert submit["index"] == result["index"] == i
        assert submit["selection"] == (
            f"decode_{capacity}" if capacity != 123 else "other_decode"
        )
        assert submit["live"] == 80 and submit["query_rows"] == 6 * capacity
        (row,) = result["ranges"]
        assert row["graph"] == template["graph"]
        assert row["duration_ms"] == duration
        assert (
            submit["before"][3]
            <= row["record_start_ns"][0]
            <= row["begin_ns"]
            <= row["return_ns"]
            <= row["record_end_ns"][1]
            <= submit["after"][0]
        )


def test_mixed_idle_peer_and_independent_streams(stream, tmp_path):
    aux = Stream(19, 100)
    events = ForwardEvents.configured(1, 2)
    with events.launch(False, (), ([32768, 0], [35, 0], [7, 0], [])):
        with device.device_range("execution", idle=True):
            stream.now += 4
            with device.device_range("branch", stream=aux, peer=stream):
                aux.now += 7
            with device.device_range("join", peer=aux):
                stream.now += 3
    stream.completed = stream.now
    events.device.poll()
    assert len(events.device.pending) == 1
    aux.completed = aux.now
    events.close()
    _, submit, result, close = records(tmp_path)
    assert submit["selection"] == "mixed_full" and submit["live"] == 0
    assert submit["after"][3] <= result["last_pending_ns"] <= result["observed_ns"]
    assert close["counts"] == {"mixed_full": 1}
    execution, branch, join = result["ranges"]
    assert (execution["duration_ms"], branch["duration_ms"], join["duration_ms"]) == (
        7,
        7,
        3,
    )
    assert (branch["stream"], branch["peer"], branch["offset_ms"]) == (19, 7, 0)
    assert (join["stream"], join["peer"], join["offset_ms"]) == (7, 19, 4)


@pytest.mark.parametrize(
    "starting,dp,expected",
    [
        (False, ([32768], [35], [7], []), "missing_peer"),
        (False, ([32768, 6], [35, 1], [7, 0], []), "invalid_work"),
        (True, ([32768, 0], [35, 0], [7, 0], []), "startup"),
        (False, ([32767, 0], [35, 0], [7, 0], []), "other_prompt"),
    ],
)
def test_rejections_and_unfinished_suffix(stream, tmp_path, starting, dp, expected):
    events = ForwardEvents.configured(1, 2)
    with events.launch(starting, (), dp):
        with device.device_range("execution", idle=True):
            stream.now += 1
    events.close()
    _, submit, result, close = records(tmp_path)
    assert submit["selection"] == expected
    assert result["error"] == "pending_at_close"
    assert "duration_ms" not in result["ranges"][0]
    assert close["dropped"] == 1


def test_bounded_backlog_and_recovery(stream, tmp_path, monkeypatch):
    monkeypatch.setattr(device, "_MAX_PENDING", 1)
    events = ForwardEvents.configured(1, 2)
    for i in range(3):
        with events.launch(False, (), ([6, 0], [1, 0], [0, 0], [])):
            with device.device_range("execution", idle=True):
                stream.now += 1
        if i:
            stream.completed = stream.now
    events.close()
    rows = records(tmp_path)
    assert [(r["index"], r["error"]) for r in rows if r["event"] == "result"] == [
        (2, "pending_limit"),
        (1, None),
        (3, None),
    ]
    assert rows[-1]["dropped"] == 1


def test_missing_capture_and_failed_submission_do_not_leak_context(stream, tmp_path):
    events = ForwardEvents.configured(1, 2)
    with pytest.raises(RuntimeError, match="model failure"):
        with events.launch(False, (), ([6, 0], [1, 0], [0, 0], [])):
            with device.device_range("decode", graph=Graph(), query_rows=576):
                raise RuntimeError("model failure")
    assert current_forward.get() is None
    events.close()
    _, _, result, close = records(tmp_path)
    assert result["error"] == "unknown_graph" and close["dropped"] == 1


def test_disabled_call_preserves_identity_and_legacy_file(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKENSPEED_REQUEST_EVENTS_DIR", str(tmp_path))
    monkeypatch.setattr(device, "_ENABLED", False)

    def operation(value):
        return value

    assert device.observe_call("target")(operation) is operation
    events = ForwardEvents.configured(0)
    with events.launch(False, ()):
        with device.device_range("execution"):
            pass
    events.close()
    (path,) = tmp_path.iterdir()
    assert path.name.startswith("forward-")
    forward, close = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert forward["forward"]["rows"] == 0 and close["dropped"] == 0


def test_cpu_projection_preserves_values_and_selects_full_mixed_group(
    monkeypatch, tmp_path
):
    from test.runtime.test_deepseek_v41_model import _config, _initialize, _mapping

    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41Attention

    monkeypatch.setenv("TOKENSPEED_REQUEST_EVENTS_DIR", str(tmp_path))
    stream = Stream(7, completed=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Event", Marker)
    torch.manual_seed(913)
    attention = DeepseekV41Attention(
        _config(), _mapping(0, 1, 1), 2, 2, None, "layers.2.attn", aux_stream=None
    )
    _initialize(attention)
    x = torch.randn(6, 128, dtype=torch.bfloat16)
    expected = attention._project_qkv(x, None)
    events = ForwardEvents.configured(1, 2)
    for rows in (32768, 32767):
        with events.launch(False, (9,), ([rows, 6], [35, 1], [7, 0], [])) as event:
            with device.device_range("execution"):
                actual = attention._project_qkv(x, None)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        events.write(event)
    events.close()
    if not os.environ.get("TOKENSPEED_DEVICE_EVENTS"):
        assert not (tmp_path / "device").exists()
        return
    _, first, result, second, other, close = records(tmp_path)
    assert close["dropped"] == 0
    assert first["selection"] == "mixed_full" and second["selection"] == "other_prompt"
    assert [r["name"] for r in other["ranges"]] == ["execution"]
    execution, qkv = result["ranges"]
    assert qkv["name"] == "qkv" and qkv["model"] == "target"
    assert (qkv["layer"], qkv["shape"], qkv["stride"]) == (2, [6, 128], [128, 1])
    assert (qkv["k"], qkv["n"]) == (128, expected.shape[1])
