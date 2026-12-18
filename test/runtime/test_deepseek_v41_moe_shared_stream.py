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

"""Stream placement of the DeepSeek V4 MoE shared expert, on one GPU.

Under Gluon Petit the shared expert is issued on the auxiliary stream before
Petit in every forward, eager and captured (HIP graphs included), and main
joins it before the routed + shared sum; with
TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1 it runs on main after Petit. It forks
before the router by default (TOKENSPEED_DSV41_SHARED_JOIN_MAIN), after it
with TOKENSPEED_DSV41_SHARED_JOIN_MAIN=0. Other backends
fork only under capture, after the routed experts, and a HIP capture keeps
that branch on the capturing stream.

The MoE layer, its ``StreamFork``, the streams, events and graphs are real. The
router, routed experts and shared expert stand in for kernels and weights;
each logs the stream it runs on. The shared expert sleeps on the device before
it writes, so a sum that does not wait for it reads unwritten rows.
"""

import os
import sys
from dataclasses import dataclass, field

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
from tokenspeed.runtime.layers.moe.utils import MoeBackend
from tokenspeed.runtime.models import deepseek_v41_moe
from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE
from tokenspeed.runtime.utils.env import global_server_args_dict

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_EXPERTS = 8
_SHARED_SLEEP_CYCLES = 1 << 24


@dataclass
class _Trace:
    """The stand-ins' calls in issue order: (name, stream it ran on)."""

    calls: list[tuple[str, torch.cuda.Stream]] = field(default_factory=list)

    def log(self, name: str) -> None:
        self.calls.append((name, torch.cuda.current_stream()))

    def stream_of(self, name: str) -> torch.cuda.Stream:
        (stream,) = [stream for call, stream in self.calls if call == name]
        return stream

    def order(self) -> list[str]:
        return [call for call, _ in self.calls]


def _moe(
    monkeypatch,
    backend: MoeBackend,
    trace: _Trace,
    aux: torch.cuda.Stream,
    routed_sleep_cycles: int = 0,
) -> DeepseekV4MoE:
    """A DeepSeek V4 MoE layer (EP4, rank 1) whose auxiliary stream is aux.

    routed_sleep_cycles: the routed experts sleep that long on the device
    before they write (0: no sleep).
    """

    class Gate(nn.Module):
        def __init__(self, config, layer_index, hash_indices_dtype):
            super().__init__()
            self.tid2eid = None
            self.e_score_correction_bias = None

        def forward(self, hidden_states):
            return hidden_states.new_zeros(hidden_states.shape[0], _EXPERTS)

    class TopK:
        def __init__(self, **kwargs):
            pass

        def __call__(self, hidden_states, router_logits, **kwargs):
            rows = hidden_states.shape[0]
            return StandardTopKOutput(
                topk_weights=hidden_states.new_ones(rows, 2, dtype=torch.float32),
                topk_ids=hidden_states.new_zeros(rows, 2, dtype=torch.int32),
                router_logits=router_logits,
            )

    class RoutedExperts:
        topk_weights_dtype = torch.float32
        supports_deferred_cuda_finalize = False
        overlaps_shared_experts = backend is MoeBackend.GLUON_PETIT

        def __init__(self, **kwargs):
            pass

        def __call__(self, *, hidden_states, **kwargs):
            trace.log("routed")
            if routed_sleep_cycles:
                torch.cuda._sleep(routed_sleep_cycles)
            return hidden_states + 1

    class SharedExpert(nn.Module):
        def forward(self, hidden_states):
            trace.log("shared")
            torch.cuda._sleep(_SHARED_SLEEP_CYCLES)
            return hidden_states + 3

    monkeypatch.setattr(deepseek_v41_moe, "get_moe_backend", lambda: backend)
    monkeypatch.setattr(deepseek_v41_moe, "DeepseekV4MoEGate", Gate)
    monkeypatch.setattr(deepseek_v41_moe, "DeepseekV4TopK", TopK)
    monkeypatch.setattr(deepseek_v41_moe, "MoELayer", RoutedExperts)
    monkeypatch.setattr(
        deepseek_v41_moe,
        "_deepseek_v4_routed_expert_quant_config",
        lambda config, quant_config: (None, False),
    )
    monkeypatch.setitem(global_server_args_dict, "moe_mxfp4_fp8_activation", False)
    mapping = Mapping(
        rank=1,
        world_size=4,
        attn_tp_size=1,
        attn_dp_size=4,
        dense_tp_size=1,
        dense_dp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
        moe_dp_size=1,
    )
    config = PretrainedConfig(
        n_shared_experts=None,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=2,
        hidden_size=256,
        moe_intermediate_size=128,
        hidden_act="silu",
        norm_topk_prob=True,
    )
    moe = DeepseekV4MoE(config, mapping, None, 0, "model.layers.0.ffn", aux)
    moe.shared_experts = SharedExpert()
    return moe


def _run(moe: DeepseekV4MoE, monkeypatch, captured: bool, rows: int = 4096):
    """Run the layer eagerly or replay one captured graph of it.

    Returns the main stream of the forward, its input and its output.
    """
    monkeypatch.setattr(deepseek_v41_moe, "get_is_capture_mode", lambda: captured)
    hidden_states = torch.randn(rows, 64, device="cuda")
    input_ids = torch.arange(rows, device="cuda")
    if not captured:
        main = torch.cuda.current_stream()
        out = moe.forward(hidden_states, input_ids, 4 * rows, rows)
        torch.cuda.synchronize()
        return main, hidden_states, out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        out = moe.forward(hidden_states, input_ids, 4 * rows, rows)
    hidden_states.copy_(torch.randn_like(hidden_states))
    graph.replay()
    torch.cuda.synchronize()
    return main, hidden_states, out


@pytest.mark.parametrize("join_main", ["default", "0"])
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "graph"])
def test_petit_issues_the_shared_expert_on_aux_before_petit(
    monkeypatch, captured, join_main
):
    """The shared expert on aux before Petit, forked before the router by
    default and after it with TOKENSPEED_DSV41_SHARED_JOIN_MAIN=0."""
    if join_main == "default":
        monkeypatch.delenv(deepseek_v41_moe.SHARED_JOIN_MAIN_ENV, raising=False)
    else:
        monkeypatch.setenv(deepseek_v41_moe.SHARED_JOIN_MAIN_ENV, join_main)
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(monkeypatch, MoeBackend.GLUON_PETIT, trace, aux)
    assert moe.shared_join_main == (join_main == "default")
    main, hidden_states, out = _run(moe, monkeypatch, captured)
    assert trace.order() == ["shared", "routed"]
    assert trace.stream_of("shared") == aux
    assert trace.stream_of("routed") == main
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "graph"])
def test_petit_fused_remap_routes_on_main_before_the_shared_branch(
    monkeypatch, captured
):
    """TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1: the router is issued on main
    inside the fork's scope, before the shared expert's branch on aux, so
    Petit follows the top-k on main with nothing forked between them; the sum
    is unchanged."""
    monkeypatch.setenv(deepseek_v41_moe.ROUTER_FUSED_REMAP_ENV, "1")
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(monkeypatch, MoeBackend.GLUON_PETIT, trace, aux)
    # No placement: nothing to map, the router only moves.
    assert moe.router_fused_remap and moe.route_remap is None
    compute_topk = moe._compute_topk_output

    def topk(*args, **kwargs):
        trace.log("topk")
        return compute_topk(*args, **kwargs)

    monkeypatch.setattr(moe, "_compute_topk_output", topk)
    main, hidden_states, out = _run(moe, monkeypatch, captured)
    assert trace.order() == ["topk", "shared", "routed"]
    assert trace.stream_of("topk") == main
    assert trace.stream_of("shared") == aux
    assert trace.stream_of("routed") == main
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


@pytest.mark.parametrize("fused_remap", [False, True], ids=["router", "fused"])
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "graph"])
def test_petit_shared_expert_serial_runs_on_main_after_petit(
    monkeypatch, captured, fused_remap
):
    """TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1: Petit, then the shared expert,
    both on main, eager and in a replayed graph, with and without the fused
    remap; the sum equals the forked order's."""
    monkeypatch.setenv(deepseek_v41_moe.SHARED_EXPERT_SERIAL_ENV, "1")
    if fused_remap:
        monkeypatch.setenv(deepseek_v41_moe.ROUTER_FUSED_REMAP_ENV, "1")
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(monkeypatch, MoeBackend.GLUON_PETIT, trace, aux)
    assert moe.shared_expert_serial and moe.router_fused_remap == fused_remap
    compute_topk = moe._compute_topk_output

    def topk(*args, **kwargs):
        trace.log("topk")
        return compute_topk(*args, **kwargs)

    monkeypatch.setattr(moe, "_compute_topk_output", topk)
    main, hidden_states, out = _run(moe, monkeypatch, captured)
    assert trace.order() == ["topk", "routed", "shared"]
    assert trace.stream_of("topk") == main
    assert trace.stream_of("routed") == main
    assert trace.stream_of("shared") == main
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "graph"])
def test_petit_shared_join_main_forks_before_the_router(monkeypatch, captured):
    """TOKENSPEED_DSV41_SHARED_JOIN_MAIN (on by default): the top-k on main
    inside the fork's scope, then the shared expert on aux, then Petit on
    main, eager and in a replayed graph; the sum equals one stream's bit for
    bit (the shared expert sleeps before it writes, so an add that did not
    wait for it would read unwritten rows)."""
    monkeypatch.delenv(deepseek_v41_moe.SHARED_JOIN_MAIN_ENV, raising=False)
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(monkeypatch, MoeBackend.GLUON_PETIT, trace, aux)
    assert moe.shared_join_main and not moe.shared_expert_serial
    assert not moe.router_fused_remap and moe.route_remap is None
    compute_topk = moe._compute_topk_output

    def topk(*args, **kwargs):
        trace.log("topk")
        return compute_topk(*args, **kwargs)

    monkeypatch.setattr(moe, "_compute_topk_output", topk)
    main, hidden_states, out = _run(moe, monkeypatch, captured)
    assert trace.order() == ["topk", "shared", "routed"]
    assert trace.stream_of("topk") == main
    assert trace.stream_of("shared") == aux
    assert trace.stream_of("routed") == main
    assert torch.equal(out, (hidden_states + 1) + (hidden_states + 3))


@pytest.mark.parametrize("join_main", [True, False], ids=["default", "join_main_0"])
def test_petit_shared_branch_overlaps_petit_in_a_replayed_graph(monkeypatch, join_main):
    """The shared expert's branch overlaps Petit in a replayed graph with
    TOKENSPEED_DSV41_SHARED_JOIN_MAIN by default and at "0" (forked before or
    after the router): the two sleeps overlap (a replay well under two sleeps
    in sequence) and the sum is one stream's bit for bit. The graph holds
    several layers' forks, as a decode graph does: the HIP runtime replays a
    graph with a single fork on one queue."""
    if join_main:
        monkeypatch.delenv(deepseek_v41_moe.SHARED_JOIN_MAIN_ENV, raising=False)
    else:
        monkeypatch.setenv(deepseek_v41_moe.SHARED_JOIN_MAIN_ENV, "0")
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(
        monkeypatch,
        MoeBackend.GLUON_PETIT,
        trace,
        aux,
        routed_sleep_cycles=_SHARED_SLEEP_CYCLES,
    )
    assert moe.shared_join_main == join_main
    monkeypatch.setattr(deepseek_v41_moe, "get_is_capture_mode", lambda: True)
    rows = 4096
    hidden_states = torch.randn(rows, 64, device="cuda")
    input_ids = torch.arange(rows, device="cuda")
    calls = 4
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [
            moe.forward(hidden_states, input_ids, 4 * rows, rows) for _ in range(calls)
        ]
    assert trace.order() == ["shared", "routed"] * calls
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    torch.cuda._sleep(_SHARED_SLEEP_CYCLES)
    end.record()
    end.synchronize()
    one_sleep_ms = start.elapsed_time(end)
    graph.replay()
    torch.cuda.synchronize()
    hidden_states.copy_(torch.randn_like(hidden_states))
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    replay_ms = start.elapsed_time(end)
    print(f"replay {replay_ms:.3f} ms, {calls} calls, one sleep {one_sleep_ms:.3f} ms")
    assert replay_ms < 1.5 * calls * one_sleep_ms, (replay_ms, one_sleep_ms)
    for out in outs:
        assert torch.equal(out, (hidden_states + 1) + (hidden_states + 3))


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "graph"])
def test_other_backends_fork_after_the_routed_experts_under_cuda_capture(
    monkeypatch, captured
):
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(monkeypatch, MoeBackend.TRITON, trace, aux)
    # TOKENSPEED_DSV41_SHARED_JOIN_MAIN is on by default for Petit layers only.
    assert not moe.shared_join_main
    main, hidden_states, out = _run(moe, monkeypatch, captured)
    forked = captured and torch.version.hip is None
    assert trace.order() == ["routed", "shared"]
    assert trace.stream_of("shared") == (aux if forked else main)
    assert trace.stream_of("routed") == main
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
