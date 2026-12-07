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

"""Stream order of the DeepSeek V4/V4.1 MoE shared expert under Gluon Petit.

Device-free: a recorder stands in for CUDA streams and events and logs every
event record and wait, every stream switch and the stream each step runs on.
With TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM on, the shared expert forks
onto the auxiliary stream before Petit, in eager forwards and in captured
graphs (HIP included), and main joins it once, after Petit and before the
sum. Off, Petit keeps one stream; other backends keep the capture-only fork,
which a HIP graph capture folds onto the capturing stream. With
TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY also on, only captured
forwards fork; an eager forward records no event and switches no stream. The
C3 fused-post path (TOKENSPEED_PETIT_FUSE_POST) forks whenever the aux switch
is on, capture-only or not.
"""

from contextlib import contextmanager
from types import MethodType, SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.models import deepseek_v41_moe
from tokenspeed.runtime.models.deepseek_v41_moe import (
    DeepseekV4MoE,
    shared_expert_stream,
)
from tokenspeed.runtime.utils import cuda_stream
from tokenspeed.runtime.utils.cuda_stream import StreamFork

_SWITCH = "TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM"
_CAPTURE_ONLY = "TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY"
_EVENTS = ("fork", "join", "checkpoint")  # StreamFork's creation order


@pytest.fixture
def recorder(monkeypatch):
    """Fake streams and events; ``calls`` logs what each stream would run."""
    # The capture-only switch is off unless a test sets it.
    monkeypatch.delenv(_CAPTURE_ONLY, raising=False)
    calls = []
    current = ["main"]
    events = []

    class Event:
        def __init__(self):
            self.name = _EVENTS[len(events)]
            events.append(self)

        def record(self, stream):
            calls.append(("record", self.name, stream))

        def wait(self, stream):
            calls.append(("wait", self.name, stream))

    @contextmanager
    def stream(s):
        current.append(s)
        calls.append(("enter", s))
        try:
            yield
        finally:
            current.pop()
            calls.append(("exit", s))

    def capture(hip, capturing):
        monkeypatch.setattr(cuda_stream.torch.version, "hip", hip)
        monkeypatch.setattr(
            cuda_stream.torch.cuda, "is_current_stream_capturing", lambda: capturing
        )
        monkeypatch.setattr(deepseek_v41_moe, "get_is_capture_mode", lambda: capturing)

    def new_fork(aux):
        events.clear()
        return StreamFork(aux)

    monkeypatch.setattr(cuda_stream.torch.cuda, "Event", Event)
    monkeypatch.setattr(cuda_stream.torch.cuda, "current_stream", lambda: current[-1])
    monkeypatch.setattr(cuda_stream.torch.cuda, "stream", stream)
    real_add = torch.add

    def add(*args, **kwargs):
        calls.append(("sum", current[-1]))
        return real_add(*args, **kwargs)

    monkeypatch.setattr(deepseek_v41_moe.torch, "add", add)
    capture(None, False)
    return SimpleNamespace(
        calls=calls, current=current, capture=capture, new_fork=new_fork
    )


def _moe(rec, stream_fork, *, use_gluon_petit):
    """DeepseekV4MoE.forward_normal over fakes that log their stream."""
    calls = rec.calls

    def topk(hidden_states, input_ids):
        calls.append(("topk", rec.current[-1]))
        return object()

    def routed(hidden_states, topk_output, num_global, max_per_gpu, do_finalize):
        calls.append(("petit", rec.current[-1]))
        return hidden_states + 1

    def shared_experts(hidden_states):
        calls.append(("shared", rec.current[-1]))
        return hidden_states + 3

    moe = SimpleNamespace(
        use_mega_moe=False,
        use_gluon_petit=use_gluon_petit,
        petit_fork_eager=deepseek_v41_moe.petit_shared_expert_eager_fork(),
        shared_experts=shared_experts,
        stream_fork=stream_fork,
        experts=SimpleNamespace(supports_deferred_cuda_finalize=False),
        _compute_topk_output=topk,
        _forward_routed_experts=routed,
    )
    for name in ("_forward_shared_experts", "forward_normal"):
        setattr(moe, name, MethodType(getattr(DeepseekV4MoE, name), moe))
    return moe


def _run(moe, rows=2):
    hidden_states = torch.ones(rows, 3, dtype=torch.float32)
    out = moe.forward_normal(hidden_states, torch.arange(rows), rows, rows)
    return hidden_states, out


# The fork recorded on main before Petit, the shared expert on aux, Petit on
# main, then one join wait on main after Petit and before the sum.
_FORKED = [
    ("topk", "main"),
    ("record", "fork", "main"),
    ("enter", "aux"),
    ("wait", "fork", "aux"),
    ("shared", "aux"),
    ("record", "join", "aux"),
    ("exit", "aux"),
    ("petit", "main"),
    ("wait", "join", "main"),
    ("sum", "main"),
]
_SERIAL = [("topk", "main"), ("petit", "main"), ("shared", "main"), ("sum", "main")]


@pytest.mark.parametrize(
    "hip, capturing",
    [(None, False), ("7.0", False), (None, True), ("7.0", True)],
    ids=["eager", "eager-hip", "cuda-graph", "hip-graph"],
)
def test_switch_on_forks_before_petit_joins_before_sum(
    recorder, monkeypatch, hip, capturing
):
    monkeypatch.setenv(_SWITCH, "1")
    recorder.capture(hip, capturing)
    fork = recorder.new_fork(shared_expert_stream("aux", use_gluon_petit=True))
    hidden_states, out = _run(_moe(recorder, fork, use_gluon_petit=True))
    calls = recorder.calls
    assert calls == _FORKED
    # No join before Petit: main's only wait is the join, after Petit.
    main_waits = [c for c in calls if c[0] == "wait" and c[2] == "main"]
    assert main_waits == [("wait", "join", "main")]
    assert calls.index(("petit", "main")) < calls.index(("wait", "join", "main"))
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))
    assert not fork._active


@pytest.mark.parametrize("value", [None, "0"])
@pytest.mark.parametrize("hip, capturing", [(None, False), ("7.0", True)])
def test_switch_off_keeps_petit_on_one_stream(
    recorder, monkeypatch, value, hip, capturing
):
    if value is None:
        monkeypatch.delenv(_SWITCH, raising=False)
    else:
        monkeypatch.setenv(_SWITCH, value)
    recorder.capture(hip, capturing)
    fork = recorder.new_fork(shared_expert_stream("aux", use_gluon_petit=True))
    hidden_states, out = _run(_moe(recorder, fork, use_gluon_petit=True))
    assert recorder.calls == _SERIAL
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


def test_switch_on_zero_rows_forks_an_empty_branch(recorder, monkeypatch):
    """An idle DP rank still enters Petit; its empty branch adds no kernel."""
    monkeypatch.setenv(_SWITCH, "1")
    fork = recorder.new_fork(shared_expert_stream("aux", use_gluon_petit=True))
    hidden_states, out = _run(_moe(recorder, fork, use_gluon_petit=True), rows=0)
    assert ("shared", "aux") not in recorder.calls
    assert recorder.calls[-2:] == [("petit", "main"), ("wait", "join", "main")]
    assert out.shape == (0, 3)


@pytest.mark.parametrize("value", [None, "1"])
def test_other_backends_keep_the_capture_only_fork(recorder, monkeypatch, value):
    """The switch leaves other backends alone: no eager fork, the branch after
    the routed experts under a CUDA graph capture, folded under a HIP one."""
    if value is None:
        monkeypatch.delenv(_SWITCH, raising=False)
    else:
        monkeypatch.setenv(_SWITCH, value)
    aux = shared_expert_stream("aux", use_gluon_petit=False)
    assert aux == "aux"

    _run(_moe(recorder, recorder.new_fork(aux), use_gluon_petit=False))
    assert recorder.calls == _SERIAL

    recorder.calls.clear()
    recorder.capture(None, True)
    _run(_moe(recorder, recorder.new_fork(aux), use_gluon_petit=False))
    assert recorder.calls == [
        ("topk", "main"),
        ("record", "fork", "main"),
        ("petit", "main"),
        ("enter", "aux"),
        ("wait", "fork", "aux"),
        ("shared", "aux"),
        ("record", "join", "aux"),
        ("exit", "aux"),
        ("wait", "join", "main"),
        ("sum", "main"),
    ]

    recorder.calls.clear()
    recorder.capture("7.0", True)
    _run(_moe(recorder, recorder.new_fork(aux), use_gluon_petit=False))
    assert recorder.calls == _SERIAL


@pytest.mark.parametrize("hip_graph", [False, True])
def test_scope_hip_graph_keeps_the_aux_stream_under_hip_capture(recorder, hip_graph):
    recorder.capture("7.0", True)
    fork = recorder.new_fork("aux")
    with fork.scope(enable=True, hip_graph=hip_graph):
        with fork.branch():
            recorder.calls.append(("branch", recorder.current[-1]))
    expected_stream = "aux" if hip_graph else "main"
    assert ("branch", expected_stream) in recorder.calls
    # Outside a HIP capture the flag changes nothing.
    recorder.calls.clear()
    recorder.capture(None, True)
    fork = recorder.new_fork("aux")
    with fork.scope(enable=True, hip_graph=hip_graph):
        with fork.branch():
            recorder.calls.append(("branch", recorder.current[-1]))
    assert ("branch", "aux") in recorder.calls


def _host_stream_ops(calls):
    """The fork's host-side stream operations: event records, stream waits
    and stream switches (entering and leaving the auxiliary stream)."""
    return {
        kind: sum(1 for call in calls if call[0] == kind)
        for kind in ("record", "wait", "enter", "exit")
    }


@pytest.mark.parametrize("capture_only", [None, "0", "1"])
@pytest.mark.parametrize(
    "hip, capturing",
    [(None, False), ("7.0", False), (None, True), ("7.0", True)],
    ids=["eager", "eager-hip", "cuda-graph", "hip-graph"],
)
def test_capture_only_keeps_eager_petit_forwards_on_main(
    recorder, monkeypatch, capture_only, hip, capturing
):
    """Captured forwards fork as before; with the capture-only switch an
    eager forward runs the shared expert on main after Petit, the switch-off
    order, and computes the same sum."""
    monkeypatch.setenv(_SWITCH, "1")
    if capture_only is None:
        monkeypatch.delenv(_CAPTURE_ONLY, raising=False)
    else:
        monkeypatch.setenv(_CAPTURE_ONLY, capture_only)
    recorder.capture(hip, capturing)
    fork = recorder.new_fork(shared_expert_stream("aux", use_gluon_petit=True))
    hidden_states, out = _run(_moe(recorder, fork, use_gluon_petit=True))
    eager_on_main = capture_only == "1" and not capturing
    assert recorder.calls == (_SERIAL if eager_on_main else _FORKED)
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))
    assert not fork._active


@pytest.mark.parametrize("capture_only", [None, "1"])
def test_fork_host_operations_per_eager_layer(recorder, monkeypatch, capture_only):
    """What the fork adds to one eager MoE layer's host launches: two event
    records (fork on main, join on aux), two stream waits (aux on the fork,
    main on the join) and two stream switches; no kernel of its own. The
    capture-only switch removes all six."""
    monkeypatch.setenv(_SWITCH, "1")
    if capture_only is None:
        monkeypatch.delenv(_CAPTURE_ONLY, raising=False)
    else:
        monkeypatch.setenv(_CAPTURE_ONLY, capture_only)
    recorder.capture("7.0", False)
    fork = recorder.new_fork(shared_expert_stream("aux", use_gluon_petit=True))
    _run(_moe(recorder, fork, use_gluon_petit=True))
    ops = _host_stream_ops(recorder.calls)
    if capture_only is None:
        assert ops == {"record": 2, "wait": 2, "enter": 1, "exit": 1}
    else:
        assert ops == {"record": 0, "wait": 0, "enter": 0, "exit": 0}
    # The same compute steps run either way.
    steps = [c for c in recorder.calls if c[0] in ("topk", "petit", "shared", "sum")]
    assert sorted(c[0] for c in steps) == ["petit", "shared", "sum", "topk"]


@pytest.mark.parametrize("capturing", [False, True])
def test_capture_only_without_the_aux_switch_stays_serial(
    recorder, monkeypatch, capturing
):
    monkeypatch.delenv(_SWITCH, raising=False)
    monkeypatch.setenv(_CAPTURE_ONLY, "1")
    recorder.capture("7.0", capturing)
    fork = recorder.new_fork(shared_expert_stream("aux", use_gluon_petit=True))
    _run(_moe(recorder, fork, use_gluon_petit=True))
    assert recorder.calls == _SERIAL


def test_capture_only_leaves_other_backends_alone(recorder, monkeypatch):
    monkeypatch.setenv(_SWITCH, "1")
    monkeypatch.setenv(_CAPTURE_ONLY, "1")
    aux = shared_expert_stream("aux", use_gluon_petit=False)
    _run(_moe(recorder, recorder.new_fork(aux), use_gluon_petit=False))
    assert recorder.calls == _SERIAL
    recorder.calls.clear()
    recorder.capture(None, True)
    _run(_moe(recorder, recorder.new_fork(aux), use_gluon_petit=False))
    assert recorder.calls[2:4] == [("petit", "main"), ("enter", "aux")]


def _c3_moe(rec, stream_fork, monkeypatch):
    """``_moe`` taking the C3 fused-post path (TOKENSPEED_PETIT_FUSE_POST),
    with Petit's combine-post scope logging the event it is told to wait for."""
    from tokenspeed_kernel.ops.moe import gluon

    @contextmanager
    def combine_post(residual, out=None, ready=None):
        rec.calls.append(("combine", ready and ready.name, rec.current[-1]))
        yield

    monkeypatch.setattr(deepseek_v41_moe, "_PETIT_FUSE_POST", True)
    monkeypatch.setattr(gluon, "petit_combine_post", combine_post)
    moe = _moe(rec, stream_fork, use_gluon_petit=True)
    moe._forward_petit_fused_post = MethodType(
        DeepseekV4MoE._forward_petit_fused_post, moe
    )
    return moe


# The C3 path: the shared expert forks before Petit and the combine waits for
# its join event; main waits for it once more when the scope closes.
_C3_FORKED = [
    ("topk", "main"),
    ("record", "fork", "main"),
    ("enter", "aux"),
    ("wait", "fork", "aux"),
    ("shared", "aux"),
    ("record", "join", "aux"),
    ("exit", "aux"),
    ("combine", "join", "main"),
    ("petit", "main"),
    ("wait", "join", "main"),
]
_C3_SERIAL = [
    ("topk", "main"),
    ("shared", "main"),
    ("combine", None, "main"),
    ("petit", "main"),
]


@pytest.mark.parametrize("switch", [None, "1"])
@pytest.mark.parametrize("capture_only", [None, "1"])
@pytest.mark.parametrize(
    "hip, capturing",
    [(None, False), ("7.0", False), (None, True), ("7.0", True)],
    ids=["eager", "eager-hip", "cuda-graph", "hip-graph"],
)
def test_c3_fused_post_forks_whenever_the_aux_switch_is_on(
    recorder, monkeypatch, switch, capture_only, hip, capturing
):
    """C3 forks the shared expert in every forward with the aux switch on,
    eager and captured (HIP graphs included); the capture-only switch does
    not apply to it. Off, it runs the shared expert on main before Petit."""
    for name, value in ((_SWITCH, switch), (_CAPTURE_ONLY, capture_only)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    recorder.capture(hip, capturing)
    fork = recorder.new_fork(shared_expert_stream("aux", use_gluon_petit=True))
    _run(_c3_moe(recorder, fork, monkeypatch))
    assert recorder.calls == (_C3_FORKED if switch else _C3_SERIAL)
    assert not fork._active


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_scope_hip_graph_branch_replays_on_the_aux_stream():
    """On a GPU: with hip_graph the captured branch is on the auxiliary
    stream on every platform, and the graph replays in order."""
    main, aux = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.zeros(16, device="cuda")
    y = torch.zeros(16, device="cuda")
    fork = StreamFork(aux)
    branch_streams = []
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=main):
        with fork.scope(enable=True, hip_graph=True):
            with fork.branch():
                branch_streams.append(torch.cuda.current_stream())
                x.add_(1)
            y.add_(2)
        y.add_(x)
    assert branch_streams == [aux]
    for replays in (1, 2):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(x, torch.full_like(x, replays))
        assert torch.equal(
            y, torch.full_like(y, replays * (replays + 1) / 2 + 2 * replays)
        )
